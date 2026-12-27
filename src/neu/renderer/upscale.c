#include "neu/renderer/upscale.h"

#include <math.h>

#include "neu/base/crc32.h"
#include "neu/base/file.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/num.h"
#include "neu/base/tag.h"
#include "neu/base/text.h"

static const struct neu_tag weights_tag = { "NEUU", "NTU1" };
static const struct neu_tag generator_tag = { "NEUI", "NFG1" };

enum {
	/* Before the floats of a NEUU file, and of a NEUI file. */
	HEADER = 12,
	GENERATOR_HEADER = 8,
	/* Threads of a group. */
	GROUP = 128,
	OUTPUT_GROUPS = NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT / GROUP,
	/*
	 * What frameMotion is told: the camera, the one before, and four floats
	 * of which it reads two.
	 */
	MOTION_ARGS = 2 * NEU_PARAMS + 4
};

static u32 gcd(u32 a, u32 b)
{
	u32 rest;

	while (b != 0) {
		rest = a % b;
		a = b;
		b = rest;
	}
	return a;
}

/*
 * Whether a file may hold weights for @ratio: a reduced fraction above 1, at
 * most 8, whose tile stays small.
 */
static bool upscale_valid(struct neu_ratio ratio)
{
	return ratio.den >= 1 && ratio.num > ratio.den &&
	       ratio.num <= 8 * ratio.den && ratio.num <= 16 &&
	       gcd(ratio.num, ratio.den) == 1;
}

void neu_upscale_weights_file(char out[NEU_UPSCALE_NAME],
			      struct neu_ratio ratio)
{
	if (ratio.den == 1)
		neu_scnprintf(out, NEU_UPSCALE_NAME, "upscale-02/x%u.neuu",
			      ratio.num);
	else
		neu_scnprintf(out, NEU_UPSCALE_NAME, "upscale-02/x%u-%u.neuu",
			      ratio.num, ratio.den);
}

/*
 * The @count floats at @from as halfs. False for one that a half cannot hold:
 * halfs end at 65504, so a larger weight would not survive the upload.
 */
static bool read_halfs(struct neu_blob *out, const u8 *from, size_t count)
{
	float value;
	size_t i;

	neu_blob_resize(out, count * sizeof(u16));
	for (i = 0; i < count; i++) {
		value = get_le_float(from + i * sizeof(float));
		if (!(fabsf(value) <= 65504.0F))
			return false;
		put_le_u16(half_from_float(value), out->data + i * sizeof(u16));
	}
	return true;
}

/* What is wrong with a file, or NULL once @out has its weights. */
static const char *parse_weights(struct neu_upscale_file *out,
				 struct neu_bytes bytes)
{
	size_t count;

	if (bytes.len < HEADER ||
	    !neu_tag_starts(&weights_tag, bytes.data, bytes.len))
		return "not a NEUU file";
	if (get_le_u32(bytes.data + 4) !=
	    neu_crc32(bytes.data + 8, bytes.len - 8))
		return "checksum mismatch";
	out->ratio.num = get_le_u16(bytes.data + 8);
	out->ratio.den = get_le_u16(bytes.data + 10);
	/* NTU1 holds a whole factor. */
	if (out->ratio.den == 0 && bytes.data[1] == 'T')
		out->ratio.den = 1;
	if (!upscale_valid(out->ratio))
		return "ratio out of range";
	count = neu_upscale_weights(out->ratio);
	if (bytes.len != HEADER + count * sizeof(float))
		return "wrong size for its ratio";
	if (!read_halfs(&out->halfs, bytes.data + HEADER, count))
		return "weight out of half range";
	return NULL;
}

int neu_upscale_parse(struct neu_upscale_file *file, struct neu_bytes bytes,
		      struct neu_err *err)
{
	const char *wrong;

	*file = (struct neu_upscale_file){ .ratio = NEU_RATIO_INIT };
	wrong = parse_weights(file, bytes);
	if (!wrong)
		return 0;
	neu_blob_free(&file->halfs);
	return neu_fail(err, -EBADMSG, "Invalid upscaler weights: %s", wrong);
}

static int read_file(struct neu_upscale_file *file, const char *path,
		     struct neu_err *err)
{
	struct neu_blob bytes __cleanup(neu_blob_free) = {};
	int ret;

	ret = neu_read_file(&bytes, path, err);
	if (ret)
		return ret;
	return neu_upscale_parse(file, neu_blob_bytes(&bytes), err);
}

/* The checked file at @path, which must be for @ratio. */
static int read_weights(struct neu_upscale_file *file, const char *path,
			struct neu_ratio ratio, struct neu_err *err)
{
	char is[NEU_NUMBER];
	char needed[NEU_NUMBER];
	int ret;

	ret = read_file(file, path, err);
	if (ret || neu_ratio_equal(file->ratio, ratio))
		return ret;
	neu_blob_free(&file->halfs);
	return neu_fail(
		err, -EINVAL,
		"Upscaler weights are for %sx, and this frame needs %sx",
		neu_fmt_float(is, neu_ratio_value(file->ratio)),
		neu_fmt_float(needed, neu_ratio_value(ratio)));
}

int neu_upscale_validate(const char *path, struct neu_ratio ratio,
			 struct neu_err *err)
{
	struct neu_upscale_file file;
	int ret;

	ret = read_weights(&file, path, ratio, err);
	if (!ret)
		neu_blob_free(&file.halfs);
	return ret;
}

static int upscale_model_upload(struct neu_upscale_model *model,
				struct neu_gpu *gpu,
				const struct neu_upscale_file *file,
				struct neu_err *err)
{
	int ret;

	model->ratio = file->ratio;
	ret = neu_gpu_alloc(&model->weights, gpu, file->halfs.len, err);
	if (ret)
		return ret;
	neu_gpu_write(gpu, model->weights, file->halfs.data, file->halfs.len);
	return 0;
}

int neu_upscale_model_load(struct neu_upscale_model *model, struct neu_gpu *gpu,
			   const char *path, struct neu_err *err)
{
	struct neu_upscale_file file;
	int ret;

	ret = read_file(&file, path, err);
	if (ret)
		return ret;
	ret = upscale_model_upload(model, gpu, &file, err);
	neu_blob_free(&file.halfs);
	return ret;
}

/* Output pixels of a frame, whose size is a whole number of tiles. */
static size_t output_pixels(struct neu_extent frame, struct neu_ratio ratio)
{
	return neu_extent_pixels(frame) / ((size_t)ratio.den * ratio.den) *
	       ratio.num * ratio.num;
}

int neu_upscale_learned_create(struct neu_upscale_learned *learned,
			       struct neu_gpu *gpu, struct neu_extent frame,
			       struct neu_ratio ratio, struct neu_err *err)
{
	const size_t pixels = neu_extent_pixels(frame);
	int ret;

	BUG_ON(!upscale_valid(ratio) || frame.width % ratio.den != 0 ||
	       frame.height % ratio.den != 0 || pixels % GROUP != 0);
	*learned =
		(struct neu_upscale_learned){ .frame = frame, .ratio = ratio };
	ret = neu_gpu_alloc(
		&learned->features, gpu,
		pixels * neu_upscale_shape(ratio).hidden * sizeof(u16), err);
	if (ret)
		return ret;
	ret = neu_gpu_alloc(&learned->box, gpu, pixels * 12, err);
	if (ret)
		return ret;
	return neu_gpu_pool(learned->history, 2, gpu,
			    output_pixels(frame, ratio) * 6, err);
}

void neu_upscale_learned_encode(struct neu_upscale_learned *learned,
				const struct neu_gpu *gpu, neu_compute_t enc,
				const struct neu_upscale_model *model,
				u32 frame, u32 motion, u32 rgb, bool history)
{
	const struct neu_ratio ratio = learned->ratio;
	const size_t pixels = neu_extent_pixels(learned->frame);
	const s32 size[] = { learned->frame.width, learned->frame.height,
			     (s32)ratio.num, (s32)ratio.den, history };
	/*
	 * The world's smaller network, as neu_upscale_shape() has it, and its
	 * thread per output pixel instead of per frame pixel.
	 */
	const bool full = ratio.den == 1;
	const size_t threads = full ? pixels :
				      output_pixels(learned->frame, ratio);
	u32 before;

	BUG_ON(!neu_ratio_equal(model->ratio, ratio));
	neu_gpu_run(gpu, enc,
		    full ? NEU_KERNEL_srFeatures : NEU_KERNEL_srFeaturesWorld,
		    NEU_BUFFERS(frame, model->weights, learned->features,
				learned->box),
		    size, ARRAY_SIZE(size), GROUP, pixels / GROUP, 1);
	before = learned->history[learned->current];
	learned->current ^= 1;
	neu_gpu_run(gpu, enc,
		    full ? NEU_KERNEL_srResolve : NEU_KERNEL_srResolveWorld,
		    NEU_BUFFERS(frame, learned->features, learned->box, motion,
				model->weights, before,
				learned->history[learned->current], rgb),
		    size, ARRAY_SIZE(size), GROUP, DIV_ROUND_UP(threads, GROUP),
		    1);
}

/* Build MetalFX, unless the device lacks it: that is no failure. */
static int create_fx(struct neu_upscale_chain *chain, const struct neu_gpu *gpu,
		     struct neu_err *err)
{
	const struct neu_extent world = chain->plan.world;
	struct neu_texture_desc desc = {
		.what = "Upscaler texture",
		.format = NEU_FORMAT_RGBA16F,
		.levels = 1,
		.width = world.width,
		.height = world.height,
	};
	u8 use[2];
	int ret;

	/* The frame is already tone mapped and gamma encoded. */
	neu_scaler_create(&chain->fx, use, gpu, world, false);
	if (!chain->fx)
		return 0;
	desc.use = NEU_USE_WRITE | use[0];
	ret = neu_texture_create(&chain->fx_input, gpu, &desc, err);
	desc.use = NEU_USE_SAMPLE | use[1];
	desc.width = NEU_OUTPUT_WIDTH;
	desc.height = NEU_OUTPUT_HEIGHT;
	if (!ret)
		ret = neu_texture_create(&chain->fx_output, gpu, &desc, err);
	if (ret)
		return ret;
	/*
	 * Use the plan's upscaler where it is available now; a learned plan
	 * switches over when its model loads.
	 */
	chain->upscaler = NEU_UPSCALER_PLATFORM;
	return 0;
}

int neu_upscale_chain_create(struct neu_upscale_chain *chain,
			     struct neu_gpu *gpu, struct neu_plan plan,
			     struct neu_err *err)
{
	const size_t pixels = neu_extent_pixels(plan.world);
	int ret;

	BUG_ON(!neu_scale_valid(plan) || !neu_plan_chained(plan));
	*chain = (struct neu_upscale_chain){ .plan = plan };
	ret = neu_gpu_alloc(&chain->frame, gpu, pixels * 8, err);
	if (ret)
		return ret;
	ret = neu_gpu_alloc(&chain->motion, gpu, pixels * 8, err);
	if (ret)
		return ret;
	ret = neu_gpu_pool(chain->depth, 2, gpu, pixels * 2, err);
	if (ret)
		return ret;
	/* A plan that asks for another upscaler never builds MetalFX. */
	if (plan.upscaler != NEU_UPSCALER_PLATFORM ||
	    neu_extent_equal(plan.world, neu_output))
		return 0;
	ret = create_fx(chain, gpu, err);
	if (ret)
		neu_upscale_chain_destroy(chain);
	return ret;
}

void neu_upscale_chain_destroy(struct neu_upscale_chain *chain)
{
	neu_scaler_release(chain->fx);
	neu_texture_release(chain->fx_input);
	neu_texture_release(chain->fx_output);
	*chain = (struct neu_upscale_chain){};
}

/* Take the weights of a file that is for the plan's ratio. */
static int use_weights(struct neu_upscale_chain *chain, struct neu_gpu *gpu,
		       const struct neu_upscale_file *file, struct neu_err *err)
{
	const size_t mark = neu_gpu_mark(gpu);
	int ret;

	if (!chain->has_learned) {
		ret = neu_upscale_learned_create(&chain->learned, gpu,
						 chain->plan.world, file->ratio,
						 err);
		if (ret) {
			neu_gpu_drop(gpu, mark);
			return ret;
		}
		chain->has_learned = true;
	}
	if (chain->has_model) {
		/*
		 * Weights for one ratio always have one size, and a struct
		 * neu_gpu keeps every buffer it allocates.
		 */
		neu_gpu_write(gpu, chain->model.weights, file->halfs.data,
			      file->halfs.len);
		return 0;
	}
	ret = upscale_model_upload(&chain->model, gpu, file, err);
	if (ret)
		return ret;
	chain->has_model = true;
	return 0;
}

int neu_upscale_chain_load(struct neu_upscale_chain *chain, struct neu_gpu *gpu,
			   const char *path, struct neu_err *err)
{
	struct neu_upscale_file file;
	int ret;

	ret = read_weights(&file, path, neu_plan_ratio(chain->plan), err);
	if (ret)
		return ret;
	ret = use_weights(chain, gpu, &file, err);
	neu_blob_free(&file.halfs);
	if (ret)
		return ret;
	neu_upscale_chain_reset(chain);
	if (chain->plan.upscaler == NEU_UPSCALER_LEARNED)
		chain->upscaler = NEU_UPSCALER_LEARNED;
	return 0;
}

int neu_upscale_chain_use(struct neu_upscale_chain *chain,
			  enum neu_upscaler upscaler, struct neu_err *err)
{
	if (upscaler == NEU_UPSCALER_LEARNED && !chain->has_model)
		return neu_fail(err, -EOPNOTSUPP,
				"Load the upscaler weights first");
	if (upscaler == NEU_UPSCALER_PLATFORM && !chain->fx)
		return neu_fail(
			err, -EOPNOTSUPP, "%s",
			chain->plan.upscaler == NEU_UPSCALER_PLATFORM ?
				"No platform upscaler on this device" :
				"The plan asks for another upscaler than the platform one");
	if (upscaler != chain->upscaler)
		neu_upscale_chain_reset(chain);
	chain->upscaler = upscaler;
	return 0;
}

void neu_upscale_chain_reset(struct neu_upscale_chain *chain)
{
	chain->has_last = false;
	neu_upscale_learned_reset(&chain->learned);
}

/*
 * The camera continues from @last closely enough for its pixels to be found
 * again: no cut, and less than a metre or about 25 degrees apart.
 */
static bool continues(const float now[NEU_PARAMS], const float last[NEU_PARAMS])
{
	const float distance2 = powi_float(now[0] - last[0], 2) +
				powi_float(now[1] - last[1], 2) +
				powi_float(now[18] - last[18], 2);
	const float yaw = now[2] * last[2] + now[3] * last[3];
	const float pitch = now[12] * last[12] + now[13] * last[13];

	return distance2 < 1.0F && yaw > 0.9F && pitch > 0.9F &&
	       fabsf(now[37] - last[37]) < 0.5F;
}

static size_t frame_groups(const struct neu_upscale_chain *chain)
{
	return neu_extent_pixels(chain->plan.world) / GROUP;
}

/* Where each pixel of the frame was in the one before. */
static void encode_motion(struct neu_upscale_chain *chain,
			  const struct neu_gpu *gpu, neu_compute_t enc,
			  u32 light, const float camera[NEU_PARAMS])
{
	s32 args[MOTION_ARGS] = {};
	u32 before;

	chain->had_history = chain->has_last && continues(camera, chain->last);
	/*
	 * The current camera, the previous one (or the same again), then the
	 * ratio and whether to reproject.
	 */
	memcpy(args, camera, sizeof(chain->last));
	memcpy(args + NEU_PARAMS, chain->had_history ? chain->last : camera,
	       sizeof(chain->last));
	args[2 * NEU_PARAMS] =
		(s32)float_bits(neu_ratio_value(neu_plan_ratio(chain->plan)));
	args[2 * NEU_PARAMS + 1] =
		(s32)float_bits(chain->had_history ? 1.0F : 0.0F);
	before = chain->depth[chain->current];
	chain->current ^= 1;
	neu_gpu_run(gpu, enc, NEU_KERNEL_frameMotion,
		    NEU_BUFFERS(light, chain->frame,
				chain->depth[chain->current], before,
				chain->motion),
		    args, ARRAY_SIZE(args), GROUP, frame_groups(chain), 1);
	memcpy(chain->last, camera, sizeof(chain->last));
	chain->has_last = true;
}

/* MetalFX has its own encoder, so it ends @enc and opens another. */
static int encode_fx(struct neu_upscale_chain *chain, const struct neu_gpu *gpu,
		     struct neu_passes *passes, neu_compute_t *enc, u32 rgb,
		     struct neu_err *err)
{
	const neu_scaler_t fx = chain->fx;
	int ret;

	neu_compute_end(*enc);
	ret = neu_passes_boundary(passes, err); /* composite */
	if (ret)
		return ret;
	/* Both textures match the descriptor and outlive the command buffer. */
	neu_scaler_input(fx, chain->fx_input, &chain->plan.world);
	neu_scaler_output(fx, chain->fx_output);
	neu_scaler_encode(fx, passes->cmd);
	ret = neu_passes_boundary(passes, err); /* MetalFX */
	if (ret)
		return ret;
	ret = neu_passes_compute(enc, passes, err);
	if (ret)
		return ret;
	neu_compute_texture(*enc, 0, chain->fx_output);
	neu_gpu_run(gpu, *enc, NEU_KERNEL_framePack, NEU_BUFFERS(rgb),
		    NEU_ARGS(), GROUP, OUTPUT_GROUPS, 1);
	return 0;
}

int neu_upscale_chain_encode(struct neu_upscale_chain *chain,
			     const struct neu_gpu *gpu,
			     struct neu_passes *passes, neu_compute_t *enc,
			     neu_texture_t world, neu_texture_t foreground,
			     u32 light, u32 rgb, const float camera[NEU_PARAMS],
			     struct neu_err *err)
{
	const enum neu_upscaler upscaler =
		chain->plain && chain->upscaler == NEU_UPSCALER_LEARNED ?
			NEU_UPSCALER_BILINEAR :
			chain->upscaler;
	const bool platform = upscaler == NEU_UPSCALER_PLATFORM;
	const neu_texture_t textures[] = { world, foreground,
					   platform ? chain->fx_input : NULL };

	BUG_ON((foreground != NULL) != chain->plan.full_frame);
	neu_compute_textures(*enc, 0, textures, ARRAY_SIZE(textures));
	neu_gpu_run(gpu, *enc, NEU_KERNEL_frameComposite,
		    NEU_BUFFERS(chain->frame),
		    NEU_ARGS(platform	 ? 1 :
			     !foreground ? 2 :
					   0),
		    GROUP, frame_groups(chain), 1);
	chain->had_history = false;
	if (upscaler == NEU_UPSCALER_LEARNED || chain->track_motion)
		encode_motion(chain, gpu, *enc, light, camera);
	else
		chain->has_last = false;
	switch (upscaler) {
	case NEU_UPSCALER_BILINEAR:
		neu_gpu_run(gpu, *enc, NEU_KERNEL_frameBilinear,
			    NEU_BUFFERS(chain->frame, rgb), NEU_ARGS(), GROUP,
			    OUTPUT_GROUPS, 1);
		return 0;
	case NEU_UPSCALER_PLATFORM:
		return encode_fx(chain, gpu, passes, enc, rgb, err);
	case NEU_UPSCALER_LEARNED:
		neu_upscale_learned_encode(&chain->learned, gpu, *enc,
					   &chain->model, chain->frame,
					   chain->motion, rgb,
					   chain->had_history);
		return 0;
	}
	BUG();
}

void neu_upscale_overlay(const struct neu_gpu *gpu, neu_compute_t enc,
			 neu_texture_t over, u32 rgb)
{
	neu_compute_texture(enc, 0, over);
	neu_gpu_run(gpu, enc, NEU_KERNEL_frameWeapon, NEU_BUFFERS(rgb),
		    NEU_ARGS(), GROUP, OUTPUT_GROUPS, 1);
}

/*
 * The weights as halfs, after checking the tag, size, checksum and range: a new
 * buffer, which the caller frees.
 */
static int generator_parse(struct neu_blob *halfs, struct neu_bytes file,
			   struct neu_err *err)
{
	*halfs = (struct neu_blob){};
	if (file.len !=
		    GENERATOR_HEADER + NEU_GENERATOR_WEIGHTS * sizeof(float) ||
	    !neu_tag_starts(&generator_tag, file.data, file.len) ||
	    get_le_u32(file.data + 4) != neu_crc32(file.data + 8, file.len - 8))
		return neu_fail(err, -EBADMSG,
				"Invalid frame generation weights");
	if (read_halfs(halfs, file.data + GENERATOR_HEADER,
		       NEU_GENERATOR_WEIGHTS))
		return 0;
	neu_blob_free(halfs);
	return neu_fail(err, -EBADMSG,
			"Frame generation weight out of half range");
}

int neu_generator_load(struct neu_generator *generator, struct neu_gpu *gpu,
		       const char *path, struct neu_err *err)
{
	struct neu_blob bytes __cleanup(neu_blob_free) = {};
	struct neu_blob halfs __cleanup(neu_blob_free) = {};
	int ret;

	ret = neu_read_model(&bytes, path, err);
	if (ret)
		return ret;
	ret = generator_parse(&halfs, neu_blob_bytes(&bytes), err);
	if (ret)
		return ret;
	ret = neu_gpu_alloc(&generator->weights, gpu, halfs.len, err);
	if (ret)
		return ret;
	neu_gpu_write(gpu, generator->weights, halfs.data, halfs.len);
	return 0;
}

void neu_generator_encode(const struct neu_generator *generator,
			  const struct neu_gpu *gpu, neu_compute_t enc,
			  u32 prev, u32 next, u32 motion,
			  struct neu_extent frame, u32 factor, u32 out)
{
	BUG_ON(factor < 1 || frame.width * factor != NEU_OUTPUT_WIDTH);
	neu_gpu_run(gpu, enc, NEU_KERNEL_fgInterpolate,
		    NEU_BUFFERS(prev, next, motion, generator->weights, out),
		    NEU_ARGS(frame.width, frame.height, (s32)factor, 1, 0),
		    GROUP, OUTPUT_GROUPS, 1);
}
