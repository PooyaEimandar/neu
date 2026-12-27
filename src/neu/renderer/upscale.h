/*
 * The end of a frame that the chain finishes (neu_plan_chained()): what drew at
 * the world extent is composited there, upscaled once to the output, by
 * bilinear filtering, by the platform scaler (MetalFX), or by NEUU, the learned
 * temporal upscaler and antialiaser, and what drew at the output size goes over
 * the result. In a full frame the robots, debris and effects draw small and the
 * first-person weapon goes over; otherwise the world alone is small and every
 * mesh goes over. NEUU is plain compute over buffers (super_resolution.metal),
 * so it ports to WebGPU and other compute APIs unchanged.
 *
 * Buffers here belong to the struct neu_gpu they were made from.
 */
#ifndef NEU_RENDERER_UPSCALE_H
#define NEU_RENDERER_UPSCALE_H

#include "neu/base/err.h"
#include "neu/base/mem.h"
#include "neu/gpu/gpu.h"
#include "neu/render/params.h"
#include "neu/renderer/inspect.h"
#include "neu/scale/scale.h"

/*
 * NEUU sizes; super_resolution.metal repeats them. Per frame pixel the inputs
 * are the channels of its 3 x 3 neighbourhood; per output pixel the head of its
 * phase gives an RGB residual and a history-trust logit.
 */
enum { NEU_UPSCALE_TAPS = 9, NEU_UPSCALE_HEAD = 4, NEU_UPSCALE_BLEND = 4 };

/*
 * The network's sizes. The tiers a whole ratio below the output upscale a full
 * frame: display colour and mesh coverage. The others upscale the world alone,
 * which no mesh covers, from more pixels, and use a smaller network.
 */
struct neu_upscale_shape {
	u32 channels;
	u32 hidden;
};

static inline struct neu_upscale_shape neu_upscale_shape(struct neu_ratio ratio)
{
	return ratio.den == 1 ? (struct neu_upscale_shape){ 4, 16 } :
				(struct neu_upscale_shape){ 3, 8 };
}

/* Floats of the convolution, of the mix and of one head. */
static inline size_t neu_upscale_conv(struct neu_upscale_shape s)
{
	return (size_t)NEU_UPSCALE_TAPS * s.channels * s.hidden + s.hidden;
}

static inline size_t neu_upscale_mix(struct neu_upscale_shape s)
{
	return (size_t)s.hidden * s.hidden + s.hidden;
}

static inline size_t neu_upscale_head(struct neu_upscale_shape s)
{
	return (size_t)s.hidden * NEU_UPSCALE_HEAD + NEU_UPSCALE_HEAD;
}

/*
 * Every weight of a NEUU file for @ratio, in file order: the convolution, the
 * mix, a head per phase (num x num output pixels per tile), the blend.
 */
static inline size_t neu_upscale_weights(struct neu_ratio ratio)
{
	const struct neu_upscale_shape s = neu_upscale_shape(ratio);

	return neu_upscale_conv(s) + neu_upscale_mix(s) +
	       (size_t)ratio.num * ratio.num * neu_upscale_head(s) +
	       NEU_UPSCALE_BLEND;
}

/* Room for any name of neu_upscale_weights_file(). */
enum { NEU_UPSCALE_NAME = 48 };
/*
 * The file of the weights for @ratio in the folder of arena weights:
 * upscale-02/x3.neuu, or x3-2.neuu for 3 / 2.
 */
void neu_upscale_weights_file(char out[NEU_UPSCALE_NAME],
			      struct neu_ratio ratio);
/* Check that @path holds sound weights for @ratio, without a GPU. */
int __must_check neu_upscale_validate(const char *path, struct neu_ratio ratio,
				      struct neu_err *err);

/*
 * A checked NEUU file: "NEUU", the CRC-32 of the rest, the ratio's num and den
 * as little-endian u16s, then neu_upscale_weights() little-endian finite
 * floats. "NTU1", the name before, holds a whole factor: its den reads 0.
 */
struct neu_upscale_file {
	struct neu_ratio ratio;
	/* The floats, as halfs in file order. */
	struct neu_blob halfs;
};

/* End with neu_blob_free(&file->halfs). After a failure there is nothing. */
int __must_check neu_upscale_parse(struct neu_upscale_file *file,
				   struct neu_bytes bytes, struct neu_err *err);

/* NEUU weights on the GPU. It has nothing to free. */
struct neu_upscale_model {
	struct neu_ratio ratio;
	u32 weights;
};

int __must_check neu_upscale_model_load(struct neu_upscale_model *model,
					struct neu_gpu *gpu, const char *path,
					struct neu_err *err);

/*
 * The learned upscaler's buffers for one frame extent: what srFeatures writes
 * and the two history images srResolve alternates between. It has nothing to
 * free.
 */
struct neu_upscale_learned {
	struct neu_extent frame;
	struct neu_ratio ratio;
	u32 features;
	u32 box;
	u32 history[2];
	/* The history image of the last output. Belongs to upscale.c. */
	u32 current;
};

/* @ratio is a reduced fraction above 1, at most 8, whose tile stays small. */
int __must_check neu_upscale_learned_create(struct neu_upscale_learned *learned,
					    struct neu_gpu *gpu,
					    struct neu_extent frame,
					    struct neu_ratio ratio,
					    struct neu_err *err);
/*
 * Encode srFeatures and srResolve from @frame and @motion (frame extent, half4)
 * into @rgb (RGB24 of the output size). With @history, blends the previous
 * output; either way this output becomes the next one's history.
 */
void neu_upscale_learned_encode(struct neu_upscale_learned *learned,
				const struct neu_gpu *gpu, neu_compute_t enc,
				const struct neu_upscale_model *model,
				u32 frame, u32 motion, u32 rgb, bool history);

static inline void
neu_upscale_learned_reset(struct neu_upscale_learned *learned)
{
	learned->current = 0;
}

/*
 * The finish of one renderer whose plan is neu_plan_chained(). Read it as you
 * like; only the functions below may change it.
 */
struct neu_upscale_chain {
	struct neu_plan plan;
	/* The one in use, which may not be the plan's. */
	enum neu_upscaler upscaler;
	/* Without networks, bilinear stands in for the learned one. */
	bool plain;
	/*
	 * The composited frame (half4 per frame pixel: display RGB and mesh
	 * coverage) and the motion of the last encode, for captures and tests.
	 */
	u32 frame;
	u32 motion;
	/* The depth of this frame and of the one before, by turns. */
	u32 depth[2];
	u32 current;
	bool has_model;
	struct neu_upscale_model model;
	/* Made with the first model. */
	bool has_learned;
	struct neu_upscale_learned learned;
	/* NULL unless the plan asks for MetalFX and the device has it. Owned. */
	neu_scaler_t fx;
	neu_texture_t fx_input;
	neu_texture_t fx_output;
	/* The camera of the last encode that looked for motion. */
	bool has_last;
	float last[NEU_PARAMS];
	/*
	 * Whether the last encode had a previous frame to reuse. Only the
	 * learned upscaler and @track_motion look for one.
	 */
	bool had_history;
	/*
	 * Compute @motion with every upscaler, not only the learned one: for
	 * training captures and frame generation. A caller may set it.
	 */
	bool track_motion;
};

/* @plan must be neu_plan_chained() and one that neu_scale_valid() accepts. */
int __must_check neu_upscale_chain_create(struct neu_upscale_chain *chain,
					  struct neu_gpu *gpu,
					  struct neu_plan plan,
					  struct neu_err *err);
void neu_upscale_chain_destroy(struct neu_upscale_chain *chain);

/*
 * Use the NEUU file at @path; its ratio must match the plan. Loading again
 * reuses the buffers.
 */
int __must_check neu_upscale_chain_load(struct neu_upscale_chain *chain,
					struct neu_gpu *gpu, const char *path,
					struct neu_err *err);
/*
 * Use bilinear, the platform scaler or the learned upscaler. The learned one
 * needs a model, and the platform one MetalFX, which only a plan that asks for
 * it builds: -EOPNOTSUPP without.
 */
int __must_check neu_upscale_chain_use(struct neu_upscale_chain *chain,
				       enum neu_upscaler upscaler,
				       struct neu_err *err);

static inline bool
neu_upscale_chain_has_platform(const struct neu_upscale_chain *chain)
{
	return chain->fx != NULL;
}

/* The next frame starts without history, as after a camera cut. */
void neu_upscale_chain_reset(struct neu_upscale_chain *chain);

/**
 * neu_upscale_chain_encode() - composite and upscale one frame
 * @chain: whose history moves on
 * @gpu: the device of its buffers
 * @passes: the frame; MetalFX splits it into more stages
 * @enc: the open encoder, which may be replaced. It is left open.
 * @world: the world at the world extent
 * @foreground: the meshes at the same extent, or NULL when the world alone
 *              is small
 * @light: the world light, whose w is the ray distance
 * @rgb: the RGB24 output
 * @camera: the camera parameters of this frame
 */
int __must_check neu_upscale_chain_encode(
	struct neu_upscale_chain *chain, const struct neu_gpu *gpu,
	struct neu_passes *passes, neu_compute_t *enc, neu_texture_t world,
	neu_texture_t foreground, u32 light, u32 rgb,
	const float camera[NEU_PARAMS], struct neu_err *err);

/*
 * Blend @over, a premultiplied HDR layer at the output size, over the upscaled
 * @rgb. The history of the upscaler never holds it.
 */
void neu_upscale_overlay(const struct neu_gpu *gpu, neu_compute_t enc,
			 neu_texture_t over, u32 rgb);

/*
 * One-frame-ahead frame generation: "NEUI", the CRC-32 of the rest, then
 * NEU_GENERATOR_WEIGHTS little-endian finite floats (5 -> 8 -> 1).
 */
enum { NEU_GENERATOR_WEIGHTS = 60 };

struct neu_generator {
	u32 weights;
};

int __must_check neu_generator_load(struct neu_generator *generator,
				    struct neu_gpu *gpu, const char *path,
				    struct neu_err *err);
/*
 * Write the output frame halfway between @prev and @next (RGB24 of the output
 * size) into @out. @motion is the chain's motion of @next against @prev, at the
 * frame extent @frame, @factor times below the output.
 */
void neu_generator_encode(const struct neu_generator *generator,
			  const struct neu_gpu *gpu, neu_compute_t enc,
			  u32 prev, u32 next, u32 motion,
			  struct neu_extent frame, u32 factor, u32 out);

#endif /* NEU_RENDERER_UPSCALE_H */
