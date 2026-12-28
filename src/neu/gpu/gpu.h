/*
 * What the renderer asks of a GPU. The build picks the backend, and a program
 * has one: there is no table of functions and no test of which it is, so a call
 * costs what the backend's own costs.
 *
 * A struct neu_gpu owns one device, one compiled shader library, its compute
 * pipelines and a table of shared buffers. Buffers are created while a session
 * loads and are addressed by index, so no frame allocates.
 *
 *	const enum neu_kernel kernels[] = { NEU_KERNEL_fill };
 *	struct neu_gpu gpu;
 *	struct neu_pass pass;
 *	double seconds;
 *	u32 out;
 *
 *	ret = neu_gpu_compile(&gpu, source, kernels, ARRAY_SIZE(kernels), err);
 *	ret = neu_gpu_alloc(&out, &gpu, 4096, err);
 *	ret = neu_gpu_begin(&pass, &gpu, err);
 *	neu_gpu_run(&gpu, pass.enc, NEU_KERNEL_fill, NEU_BUFFERS(out),
 *		    NEU_ARGS(width, height), 64, 16, 1);
 *	ret = neu_gpu_finish(&seconds, pass.cmd, pass.enc, err);
 *	...
 *	neu_gpu_destroy(&gpu);
 *
 * The backend's types.h defines struct neu_gpu, whose slots are the table, and:
 *
 *	neu_buffer_t neu_texture_t neu_pipeline_t neu_depth_t neu_target_t
 *	neu_fence_t neu_scaler_t
 *		Owned. Each has a neu_x_create() and a neu_x_release(), which
 *		also takes NULL.
 *	neu_cmd_t neu_compute_t neu_draw_t neu_blit_t neu_queue_t
 *		Borrowed: the first four die with the enclosing NEU_POOL.
 *	NEU_OFFSET_STEP
 *		A constant. A pass binds a buffer at a multiple of this many
 *		bytes.
 *	NEU_PIXEL_BYTES NEU_TAG_BYTES NEU_SHORT_BYTES
 *		Constants. The bytes that a kernel writes for an RGB24 pixel,
 *		for the tag of a surface and for a 16-bit integer: 3, 1 and 2,
 *		or 4 each where it can only write whole words. Such a word has
 *		the value in its low bits, and red in the lowest of a pixel.
 *	NEU_GPU_NAME
 *		A string literal: the API's name for people, as in the title of
 *		the player's window.
 *	NEU_HAS_PRESENT_AT NEU_HAS_CLOCK_HOLD NEU_HAS_SCALER
 *	NEU_HAS_SECOND_THREAD
 *		Macros, each 1 or 0 and for the player: whether a frame can be
 *		shown at a chosen time, whether neu/gpu/hold.h does anything,
 *		whether neu_scaler_create() may give a scaler, and whether one
 *		thread can load a struct neu_gpu while another draws with its
 *		own.
 *	NEU_POOL
 *		Goes before a block. Open one per frame, around everything that
 *		uses what is borrowed.
 */
#ifndef NEU_GPU_GPU_H
#define NEU_GPU_GPU_H

#if defined(NEU_GPU_METAL)
#include "neu/gpu/metal/types.h"
#elif defined(NEU_GPU_WEBGPU)
#include "neu/gpu/webgpu/types.h"
#elif defined(NEU_GPU_VULKAN)
#include "neu/gpu/vulkan/types.h"
#else
#error "Choose neu::gpu_metal, neu::gpu_vulkan or neu::gpu_webgpu"
#endif

#include "neu/base/err.h"
#include "neu/base/mem.h"
#include "neu/gpu/kernels.h"
#include "neu/scale/scale.h"

/* In place of the index of a buffer: there is none. */
#define NEU_NO_BUFFER UINT32_MAX

/* A command buffer with its open compute encoder, both borrowed. */
struct neu_pass {
	neu_cmd_t cmd;
	neu_compute_t enc;
};

/* The device. */

/**
 * neu_gpu_compile() - open the default device and build its pipelines
 * @gpu: written only by this call; empty when it fails
 * @source: the text of the shaders, not kept
 * @kernels: the @nr kernels to build a pipeline for
 */
int __must_check neu_gpu_compile(struct neu_gpu *gpu, struct neu_bytes source,
				 const enum neu_kernel *kernels, size_t nr,
				 struct neu_err *err);
/* Release everything, once each command was waited for or drained. */
void neu_gpu_destroy(struct neu_gpu *gpu);

/* Alive until the enclosing NEU_POOL ends. */
const char *neu_gpu_device_name(const struct neu_gpu *gpu);
/* The samples of a pixel that smooth edges: 4, or 1 where the GPU cannot. */
u8 neu_gpu_samples(const struct neu_gpu *gpu);
/* Whether it reads textures of the ASTC formats. */
bool neu_gpu_has_astc(const struct neu_gpu *gpu);

#if NEU_PATH_REFERENCE
/* The threads of @kernel that run in lockstep. */
size_t neu_gpu_simd_width(const struct neu_gpu *gpu, enum neu_kernel kernel);
#endif

/* The table of buffers. */

/* Add a zero-filled shared buffer of @n bytes. */
int __must_check neu_gpu_alloc(u32 *id, struct neu_gpu *gpu, size_t n,
			       struct neu_err *err);
/* Add @count buffers of @n bytes each. */
int __must_check neu_gpu_pool(u32 *ids, size_t count, struct neu_gpu *gpu,
			      size_t n, struct neu_err *err);
/* Add a buffer holding a file that must be exactly @n bytes long. */
int __must_check neu_gpu_load(u32 *id, struct neu_gpu *gpu, const char *path,
			      size_t n, struct neu_err *err);

/*
 * Temporary upload and decode buffers during synchronous preparation: take the
 * mark, add buffers and use them, then drop all that were added since. Drop
 * them on the way out of an error too.
 */
static inline size_t neu_gpu_mark(const struct neu_gpu *gpu)
{
	return gpu->nr_slots;
}

void neu_gpu_drop(struct neu_gpu *gpu, size_t mark);

static inline size_t neu_gpu_len(const struct neu_gpu *gpu, u32 id)
{
	DEBUG_BUG_ON(id >= gpu->nr_slots);
	return gpu->slots[id].len;
}

/* The buffer itself, which @gpu goes on owning. */
static inline neu_buffer_t neu_gpu_buffer(const struct neu_gpu *gpu, u32 id)
{
	DEBUG_BUG_ON(id >= gpu->nr_slots);
	return gpu->slots[id].buffer;
}

/**
 * neu_gpu_write() - copy to the start of a buffer
 * @gpu: holds the buffer
 * @id: which
 * @data: @len bytes
 * @len: a multiple of four, as a GPU copies whole words, or all of the buffer:
 *       a backend may fill up its last word
 *
 * Never while the GPU uses the buffer: write before submission, or once the
 * previous command was waited for or drained.
 */
void neu_gpu_write(const struct neu_gpu *gpu, u32 id, const void *data,
		   size_t len);

/**
 * neu_gpu_read() - copy the start of a buffer out
 * @out: @len bytes
 * @gpu: holds the buffer
 * @id: which
 * @len: a multiple of four, as a GPU copies whole words
 *
 * It waits until the GPU has done what was committed before and writes the
 * buffer. It also allocates, so it is for tests, tools and recordings only.
 */
int __must_check neu_gpu_read(void *out, const struct neu_gpu *gpu, u32 id,
			      size_t len, struct neu_err *err);

/*
 * What a session loads beside the table: buffers that the GPU keeps to itself,
 * textures, pipelines and passes. Each says in advance what it is for, which
 * some backends must know when they create it.
 */

/*
 * The CPU never sees it, and the GPU does not order its uses: a neu_fence_t
 * does.
 */
int __must_check neu_buffer_create(neu_buffer_t *out, const struct neu_gpu *gpu,
				   size_t n, struct neu_err *err);

/* RGB in sRGB and alpha linear where the name ends so, all linear elsewhere. */
enum neu_format : u8 {
	NEU_FORMAT_RGBA8,
	NEU_FORMAT_RGBA8_SRGB,
	NEU_FORMAT_RG8,
	NEU_FORMAT_R16F,
	NEU_FORMAT_RGBA16F,
	NEU_FORMAT_DEPTH32F,
	/* By the texels of a block, across and down. */
	NEU_FORMAT_ASTC_4X4,
	NEU_FORMAT_ASTC_4X4_SRGB,
	NEU_FORMAT_ASTC_5X4,
	NEU_FORMAT_ASTC_5X4_SRGB,
	NEU_FORMAT_ASTC_5X5,
	NEU_FORMAT_ASTC_5X5_SRGB,
	NEU_FORMAT_ASTC_6X5,
	NEU_FORMAT_ASTC_6X5_SRGB,
	NEU_FORMAT_ASTC_6X6,
	NEU_FORMAT_ASTC_6X6_SRGB,
	NEU_FORMAT_ASTC_8X5,
	NEU_FORMAT_ASTC_8X5_SRGB,
	NEU_FORMAT_ASTC_8X6,
	NEU_FORMAT_ASTC_8X6_SRGB,
	NEU_FORMAT_ASTC_8X8,
	NEU_FORMAT_ASTC_8X8_SRGB,
	NEU_FORMAT_ASTC_10X5,
	NEU_FORMAT_ASTC_10X5_SRGB,
	NEU_FORMAT_ASTC_10X6,
	NEU_FORMAT_ASTC_10X6_SRGB,
	NEU_FORMAT_ASTC_10X8,
	NEU_FORMAT_ASTC_10X8_SRGB,
	NEU_FORMAT_ASTC_10X10,
	NEU_FORMAT_ASTC_10X10_SRGB,
	NEU_FORMAT_ASTC_12X10,
	NEU_FORMAT_ASTC_12X10_SRGB,
	NEU_FORMAT_ASTC_12X12,
	NEU_FORMAT_ASTC_12X12_SRGB,
	NEU_FORMATS
};

enum neu_shape : u8 {
	NEU_SHAPE_2D,
	NEU_SHAPE_ARRAY,
	NEU_SHAPE_3D,
	NEU_SHAPE_CUBE
};

/*
 * What a texture is for. Two things need no flag: neu_texture_fill() may write
 * any texture of colours, and neu_blit_mips() any with more than one level that
 * is not ASTC.
 */
enum {
	NEU_USE_SAMPLE = BIT(0), /* a shader reads it */
	NEU_USE_WRITE = BIT(1), /* a kernel writes it */
	NEU_USE_TARGET = BIT(2), /* a pass draws into it */
	NEU_USE_SRGB_VIEW = BIT(3) /* neu_texture_srgb() follows */
};

struct neu_texture_desc {
	/* Names it in an error. */
	const char *what;
	enum neu_shape shape;
	enum neu_format format;
	/* NEU_USE_* */
	u8 use;
	/*
	 * Of a pixel: 0 and 1 are one. A target with more that no shader reads
	 * takes no memory where the GPU can draw it in tiles.
	 */
	u8 samples;
	/* 0 for the whole chain, down to one texel. */
	u8 levels;
	u32 width;
	u32 height;
	/* The depth in 3D, the layers of an array, and otherwise unused. */
	u32 depth;
};

int __must_check neu_texture_create(neu_texture_t *out,
				    const struct neu_gpu *gpu,
				    const struct neu_texture_desc *desc,
				    struct neu_err *err);
/* An owned view of an RGBA8 texture that decodes sRGB when it is read. */
int __must_check neu_texture_srgb(neu_texture_t *out, neu_texture_t texture,
				  struct neu_err *err);
/**
 * neu_texture_fill() - copy texels into a texture or an array
 * @texture: made from @desc
 * @gpu: the device it is on
 * @blit: does the copy, once it is committed
 * @desc: as it was for neu_texture_create()
 * @levels: how many to fill, from the largest
 * @data: exactly these: level by level, layer by layer within a level, and row
 *        by row of blocks within a layer, as in a NEUP entry (neu/base/pack.h).
 *        Not kept
 */
int __must_check neu_texture_fill(neu_texture_t texture,
				  const struct neu_gpu *gpu, neu_blit_t blit,
				  const struct neu_texture_desc *desc,
				  u32 levels, struct neu_bytes data,
				  struct neu_err *err);

/* The depth tests there are. Everything that is drawn is tested. */
enum neu_depth_mode : u8 {
	/* Nearer than what is there, and takes its place. */
	NEU_DEPTH_WRITE,
	/* Nearer. */
	NEU_DEPTH_READ,
	/* The visible surface, drawn again. */
	NEU_DEPTH_EQUAL,
	NEU_DEPTH_MODES
};

int __must_check neu_depth_create(neu_depth_t *out, const struct neu_gpu *gpu,
				  enum neu_depth_mode mode,
				  struct neu_err *err);

enum neu_blend : u8 {
	NEU_BLEND_NONE,
	/* Over what is there. The colour is multiplied with its alpha. */
	NEU_BLEND_OVER,
	/* Leaves the colour alone. */
	NEU_BLEND_NO_COLOR
};

/* It draws into NEU_FORMAT_RGBA16F and NEU_FORMAT_DEPTH32F. */
struct neu_pipeline_desc {
	/* Functions of the shaders. Without a fragment it draws depth alone. */
	const char *vertex;
	const char *fragment;
	enum neu_blend blend;
	/* As its targets have. */
	u8 samples;
	/* BIT(mode) of each neu_depth_mode it is used with. Unused on Metal. */
	u8 depths;
};

int __must_check neu_pipeline_create(neu_pipeline_t *out,
				     const struct neu_gpu *gpu,
				     const struct neu_pipeline_desc *desc,
				     struct neu_err *err);

/*
 * What a render pass draws into. Every pass starts from no colour and the
 * farthest depth, and keeps the colour.
 */
struct neu_target_desc {
	/* NULL to draw depth alone. */
	neu_texture_t color;
	/* Takes the colour when that has more samples than one, or NULL. */
	neu_texture_t resolve;
	neu_texture_t depth;
	/* A shader reads the depth afterwards. */
	bool keep_depth;
};

/* Every frame uses the one target. It keeps its textures alive. */
int __must_check neu_target_create(neu_target_t *out, const struct neu_gpu *gpu,
				   const struct neu_target_desc *desc,
				   struct neu_err *err);

/* Makes a render pass wait for what a compute pass wrote. */
int __must_check neu_fence_create(neu_fence_t *out, const struct neu_gpu *gpu,
				  struct neu_err *err);

/**
 * neu_scaler_create() - build the platform's own upscaler to the output's size
 * @out: NULL where the platform has none for this GPU
 * @use: what its input and its output have to be created for, beside what the
 *       caller does with them: NEU_USE_*, or 0 when there is no scaler
 * @size: of the input, an NEU_FORMAT_RGBA16F as the output is
 * @hdr: the colours are light, not yet tone mapped for a screen
 */
void neu_scaler_create(neu_scaler_t *out, u8 use[2], const struct neu_gpu *gpu,
		       struct neu_extent size, bool hdr);

/* A frame. Nothing from here on allocates. */

/* A new command buffer, and one with an open compute encoder. */
int __must_check neu_gpu_command(neu_cmd_t *cmd, const struct neu_gpu *gpu,
				 struct neu_err *err);
int __must_check neu_gpu_begin(struct neu_pass *pass, const struct neu_gpu *gpu,
			       struct neu_err *err);
/*
 * End encoding, commit and wait. The second only waits, for a command buffer
 * that was committed. @seconds is the GPU's time, and may be NULL.
 */
int __must_check neu_gpu_finish(double *seconds, neu_cmd_t cmd,
				neu_compute_t enc, struct neu_err *err);
int __must_check neu_gpu_wait(double *seconds, neu_cmd_t cmd,
			      struct neu_err *err);

/*
 * The two lists of a dispatch, each a pointer and a count. Either may be empty,
 * and an array may stand for either: args, ARRAY_SIZE(args). An argument that
 * is a float goes in as its bits.
 */
#define NEU_BUFFERS(...)              \
	(const u32[]){ __VA_ARGS__ }, \
		sizeof((const u32[]){ __VA_ARGS__ }) / sizeof(u32)
#define NEU_ARGS(...)                 \
	(const s32[]){ __VA_ARGS__ }, \
		sizeof((const s32[]){ __VA_ARGS__ }) / sizeof(s32)

/**
 * neu_gpu_run() - dispatch a kernel
 * @gpu: holds the pipeline; it is a mistake to ask for one it did not compile
 * @enc: an open compute encoder
 * @kernel: which
 * @buffers: @nr buffers of the table; the first is bound to index 0
 * @args: @nr_args numbers, copied to the index after the last buffer
 * @t: threads in a group, the same each time that @gpu runs @kernel
 * @x: groups across
 * @y: groups down
 *
 * Some backends need @t to build a pipeline. Each kernel of the renderer has
 * the same one in every session but glowSource and glowSpread: they get 64 or
 * 128 by the size of the world, so neu_gpu_compile() can build both.
 */
void neu_gpu_run(const struct neu_gpu *gpu, neu_compute_t enc,
		 enum neu_kernel kernel, const u32 *buffers, size_t nr,
		 const s32 *args, size_t nr_args, size_t t, size_t x, size_t y);

/*
 * The rest is inline, in the backend's encode.h: on Metal each is the message
 * it stands for. Indices are those of the shaders. What is bound stays bound
 * until the encoder ends, and bytes are copied. A _begin() gives NULL when the
 * GPU is lost.
 */

/* Command buffers. The GPU starts them in the order they are committed. */
static __always_inline void neu_cmd_commit(neu_cmd_t cmd);
/* Where @cmd runs, for a pass of another module that has to follow it. */
static __always_inline neu_queue_t neu_cmd_queue(neu_cmd_t cmd);
/*
 * End a frame that was committed from @first to @last. @span is when the GPU
 * began and ended it, in seconds. Metal waits for this frame. A backend that
 * must not wait returns at once, with the span of the newest one that is done.
 * Before there is one it gives 0 and 0, so that the difference is 0.
 *
 * Either way the caller takes the frame for done, and may write its buffers,
 * release what it used and destroy the device. A backend that did not wait has
 * to make that safe while the GPU is still at work.
 *
 * @last points to where the caller has it, as reading it again after the wait
 * costs less than keeping it.
 */
static __always_inline int __must_check neu_cmd_drain(double span[2],
						      neu_cmd_t first,
						      const neu_cmd_t *last,
						      struct neu_err *err);
/*
 * For the inspector, about one of the command buffers of a frame that is done:
 * why the GPU failed it, or NULL when it did not, and the seconds it took. The
 * text is borrowed.
 */
static __always_inline const char *neu_cmd_failure(neu_cmd_t cmd);
static __always_inline double neu_cmd_seconds(neu_cmd_t cmd);

/* Compute passes. In the second, dispatches may run at once. */
static __always_inline neu_compute_t neu_compute_begin(neu_cmd_t cmd);
static __always_inline neu_compute_t neu_compute_begin_parallel(neu_cmd_t cmd);
/*
 * A texture may be NULL when the arguments keep the kernel from touching it. A
 * backend that needs one in every slot binds one of its own, a single texel.
 */
static __always_inline void neu_compute_texture(neu_compute_t enc, u32 slot,
						neu_texture_t texture);
static __always_inline void neu_compute_textures(neu_compute_t enc, u32 first,
						 const neu_texture_t *textures,
						 size_t nr);
/* From byte @at on, a multiple of NEU_OFFSET_STEP. */
static __always_inline void neu_compute_buffer(neu_compute_t enc, u32 slot,
					       neu_buffer_t buffer, size_t at);
static __always_inline void neu_compute_bytes(neu_compute_t enc, u32 slot,
					      const void *data, size_t len);
/* What was dispatched so far is what neu_draw_wait() waits for. */
static __always_inline void neu_compute_signal(neu_compute_t enc,
					       neu_fence_t fence);
static __always_inline void neu_compute_end(neu_compute_t enc);

/* Render passes. Set a pipeline and a depth test before the first draw. */
static __always_inline neu_draw_t neu_draw_begin(neu_cmd_t cmd,
						 neu_target_t target);
/* Hold the vertices back until the fence was signalled. */
static __always_inline void neu_draw_wait(neu_draw_t draw, neu_fence_t fence);
static __always_inline void neu_draw_pipeline(neu_draw_t draw,
					      neu_pipeline_t pipeline);
static __always_inline void neu_draw_depth(neu_draw_t draw, neu_depth_t depth);

/*
 * neu_draw_viewport(draw, view) draws into a part of the target. It is a macro,
 * and @view a neu_viewport_t, which the backend defines: as an argument of a
 * function it would be copied once more. It is a struct of six doubles: where
 * the part starts, across and down, then width, height, znear and zfar. The
 * last two are the part of the depth range that it fills.
 */

static __always_inline void neu_draw_scissor(neu_draw_t draw, size_t x,
					     size_t y, size_t width,
					     size_t height);
/* From byte @at on, a multiple of NEU_OFFSET_STEP. */
static __always_inline void neu_vertex_buffer(neu_draw_t draw, u32 slot,
					      neu_buffer_t buffer, size_t at);
static __always_inline void neu_vertex_bytes(neu_draw_t draw, u32 slot,
					     const void *data, size_t len);
/* From byte @at on, a multiple of NEU_OFFSET_STEP. */
static __always_inline void neu_fragment_buffer(neu_draw_t draw, u32 slot,
						neu_buffer_t buffer, size_t at);
static __always_inline void neu_fragment_bytes(neu_draw_t draw, u32 slot,
					       const void *data, size_t len);
static __always_inline void neu_fragment_textures(neu_draw_t draw, u32 first,
						  const neu_texture_t *textures,
						  size_t nr);
/* Triangles from @nr vertices, starting at number @first. */
static __always_inline void neu_draw_triangles(neu_draw_t draw, size_t first,
					       size_t nr);
/* The same, @instances times. */
static __always_inline void neu_draw_instances(neu_draw_t draw, size_t first,
					       size_t nr, size_t instances);
/* The same, from @nr of the u32 in @indices, starting at number @first. */
static __always_inline void neu_draw_indexed(neu_draw_t draw,
					     neu_buffer_t indices, size_t first,
					     size_t nr);
static __always_inline void neu_draw_end(neu_draw_t draw);

/* Copies. The second fills every smaller level from the largest. */
static __always_inline neu_blit_t neu_blit_begin(neu_cmd_t cmd);
static __always_inline void neu_blit_mips(neu_blit_t blit,
					  neu_texture_t texture);
static __always_inline void neu_blit_end(neu_blit_t blit);

/*
 * Upscale the texels of @from within @size into @to, two textures that were
 * created for it. Set both before each neu_scaler_encode(), when no encoder may
 * be open.
 */
static __always_inline void neu_scaler_input(neu_scaler_t scaler,
					     neu_texture_t from,
					     const struct neu_extent *size);
static __always_inline void neu_scaler_output(neu_scaler_t scaler,
					      neu_texture_t to);
static __always_inline void neu_scaler_encode(neu_scaler_t scaler,
					      neu_cmd_t cmd);

static __always_inline size_t neu_texture_height(neu_texture_t texture);

/*
 * Give back what neu_x_create() made. NULL is fine. The backend also defines
 * __free(neu_texture), with DEFINE_FREE() of neu/base/cleanup.h.
 */
static __always_inline void neu_buffer_release(neu_buffer_t buffer);
static __always_inline void neu_texture_release(neu_texture_t texture);
static __always_inline void neu_depth_release(neu_depth_t depth);
static __always_inline void neu_pipeline_release(neu_pipeline_t pipeline);
static __always_inline void neu_target_release(neu_target_t target);
static __always_inline void neu_fence_release(neu_fence_t fence);
static __always_inline void neu_scaler_release(neu_scaler_t scaler);

#if defined(NEU_GPU_METAL)
#include "neu/gpu/metal/encode.h"
#elif defined(NEU_GPU_WEBGPU)
#include "neu/gpu/webgpu/encode.h"
#elif defined(NEU_GPU_VULKAN)
#include "neu/gpu/vulkan/encode.h"
#endif

#endif /* NEU_GPU_GPU_H */
