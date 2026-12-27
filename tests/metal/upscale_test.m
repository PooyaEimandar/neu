/*
 * NEUU, the learned temporal upscaler: file validation, the bilinear base, the
 * direction of reprojection, and the trained weights against their MLX
 * reference. Also the weapon layer's blend over the upscaled frame.
 */
#include "neu/renderer/upscale.h"

#include <math.h>
#include <unistd.h>

#include "neu/base/crc32.h"
#include "neu/base/file.h"
#include "neu/base/half.h"
#include "neu/base/le.h"
#include "neu/base/num.h"
#include "neu/base/text.h"
#include "neu/gpu/embedded.h"
#include "neu/renderer/practice.h"
#include "neu/renderer/viewmodel.h"
#include "test.h"

/* A small frame, and the output three times its size. */
enum {
	FRAME_W = 64,
	FRAME_H = 36,
	FACTOR = 3,
	PIXELS = FRAME_W * FRAME_H,
	OUT_W = FRAME_W * FACTOR,
	OUT_H = FRAME_H * FACTOR
};

static const struct neu_extent frame_extent = { FRAME_W, FRAME_H };
static const struct neu_ratio whole = { FACTOR, 1 };
/* Of the four tiers. */
static const struct neu_ratio ratios[] = {
	{ 3, 1 },
	{ 5, 1 },
	{ 3, 2 },
	{ 15, 8 },
};

static void compile(struct neu_gpu *gpu)
{
	static const enum neu_kernel kernels[] = { NEU_KERNELS_UPSCALE(
		NEU_KERNEL_ID) };
	struct neu_err err;

	CHECK_OK(neu_gpu_compile(gpu, neu_embedded_super_resolution_metal(),
				 kernels, ARRAY_SIZE(kernels), &err),
		 &err);
}

static u32 alloc(struct neu_gpu *gpu, size_t size)
{
	struct neu_err err;
	u32 id;

	CHECK_OK(neu_gpu_alloc(&id, gpu, size, &err), &err);
	return id;
}

static void seal(struct neu_blob *file)
{
	put_le_u32(neu_crc32(file->data + 8, file->len - 8), file->data + 4);
}

/*
 * A NEUU file for @ratio, to free, whose weights come from @weight, or are 0
 * for NULL.
 */
static struct neu_blob make_file(struct neu_ratio ratio,
				 float (*weight)(size_t i, const void *ctx),
				 const void *ctx)
{
	const size_t count = neu_upscale_weights(ratio);
	struct neu_blob out = {};
	size_t i;

	neu_blob_append(&out, "NEUU", 4);
	neu_blob_resize(&out, 12 + 4 * count);
	put_le_u16((u16)ratio.num, out.data + 8);
	put_le_u16((u16)ratio.den, out.data + 10);
	for (i = 0; i < count; i++)
		put_le_float(weight ? weight(i, ctx) : 0.0F,
			     out.data + 12 + 4 * i);
	seal(&out);
	return out;
}

static struct neu_blob zeros(struct neu_ratio ratio)
{
	return make_file(ratio, NULL, NULL);
}

/* Whether the bytes parse as a file, whose ratio goes to @ratio. */
static bool parses(struct neu_bytes bytes, struct neu_ratio *ratio)
{
	struct neu_upscale_file file;
	struct neu_err err;
	int ret;

	ret = neu_upscale_parse(&file, bytes, &err);
	if (ret) {
		CHECK_EQ(ret, -EBADMSG);
		CHECK(!file.halfs.data);
		return false;
	}
	CHECK_EQ(file.halfs.len, 2 * neu_upscale_weights(file.ratio));
	if (ratio)
		*ratio = file.ratio;
	neu_blob_free(&file.halfs);
	return true;
}

static bool blob_parses(const struct neu_blob *blob)
{
	return parses(neu_blob_bytes(blob), NULL);
}

static void temporary(char path[NEU_PATH])
{
	neu_scnprintf(path, NEU_PATH, "%sneu-upscale-test-%d.neuu",
		      NSTemporaryDirectory().fileSystemRepresentation,
		      getpid());
}

static void write_blob(const char *path, const struct neu_blob *blob)
{
	struct neu_err err;

	CHECK_OK(neu_write_file(path, blob->data, blob->len, &err), &err);
}

/* Load the weights of @file through a file on disk. @file is freed. */
static struct neu_upscale_model load(struct neu_gpu *gpu, struct neu_blob file)
{
	struct neu_upscale_model model;
	char path[NEU_PATH];
	struct neu_err err;

	temporary(path);
	write_blob(path, &file);
	CHECK_OK(neu_upscale_model_load(&model, gpu, path, &err), &err);
	CHECK_OK(neu_remove_file(path, &err), &err);
	neu_blob_free(&file);
	return model;
}

/* Write pixel @i of a half4 frame: @rgb and zero coverage. */
static void put_pixel(struct neu_gpu *gpu, u32 frame, size_t i,
		      const float rgb[3])
{
	u8 *at = neu_gpu_data(gpu, frame) + i * 8;
	u32 k;

	for (k = 0; k < 4; k++)
		put_le_u16(half_from_float(k < 3 ? rgb[k] : 0.0F), at + k * 2);
}

static double run(const struct neu_gpu *gpu,
		  struct neu_upscale_learned *learned,
		  const struct neu_upscale_model *model, u32 frame, u32 motion,
		  u32 rgb, bool history)
{
	struct neu_pass pass;
	struct neu_err err;
	double seconds;

	@autoreleasepool {
		CHECK_OK(neu_gpu_begin(&pass, gpu, &err), &err);
		neu_upscale_learned_encode(learned, gpu, pass.enc, model, frame,
					   motion, rgb, history);
		CHECK_OK(neu_gpu_finish(&seconds, pass.cmd, pass.enc, &err),
			 &err);
	}
	return seconds;
}

static struct neu_upscale_learned
create(struct neu_gpu *gpu, struct neu_extent frame, struct neu_ratio ratio)
{
	struct neu_upscale_learned learned;
	struct neu_err err;

	CHECK_OK(neu_upscale_learned_create(&learned, gpu, frame, ratio, &err),
		 &err);
	return learned;
}

static float gradient(size_t x, size_t y)
{
	return 0.1F + 0.012F * (float)x + 0.004F * (float)y;
}

/* composite's tone curve before gamma, and its inverse by bisection. */
static double curve(double v)
{
	return clamp(v * (2.51 * v + 0.03) / (v * (2.43 * v + 0.59) + 0.14),
		     0.0, 1.0);
}

static double uncurve(double y)
{
	double lo = 0.0;
	double hi = 8.0;
	double mid;
	u32 i;

	for (i = 0; i < 60; i++) {
		mid = 0.5 * (lo + hi);
		if (curve(mid) < y)
			lo = mid;
		else
			hi = mid;
	}
	return lo;
}

/* The byte composite writes for HDR @v, vignette included. */
static u8 display(double v)
{
	return (u8)round(pow(curve(max(v, 0.0)), 1.0 / 2.2) * 255.0);
}

struct bad_weight {
	size_t at;
	float value;
};

/* One weight, and 0 for the others. */
static float only(size_t i, const void *ctx)
{
	const struct bad_weight *bad = ctx;

	return i == bad->at ? bad->value : 0.0F;
}

/* @blob with another ratio in its header. */
static bool parses_as(const struct neu_blob *blob, u16 num, u16 den)
{
	struct neu_blob other __cleanup(neu_blob_free) = {};

	neu_blob_append(&other, blob->data, blob->len);
	put_le_u16(num, other.data + 8);
	put_le_u16(den, other.data + 10);
	seal(&other);
	return blob_parses(&other);
}

static void check_ratios_that_are_refused(void)
{
	static const struct neu_ratio refused[] = {
		{ 0, 1 }, { 1, 1 }, { 9, 1 }, { 17, 8 }, { 6, 4 }, { 2, 3 },
	};
	size_t i;

	for (i = 0; i < ARRAY_SIZE(refused); i++) {
		struct neu_blob file __cleanup(neu_blob_free) =
			zeros(refused[i]);

		CHECK(!blob_parses(&file));
	}
}

static void check_weights_that_are_refused(void)
{
	const float bad[] = { nanf(""), INFINITY, 1.0e6F };
	size_t i;

	for (i = 0; i < ARRAY_SIZE(bad); i++) {
		struct neu_blob file __cleanup(neu_blob_free) = make_file(
			whole, only, &(struct bad_weight){ 40, bad[i] });

		/* It also checks that the failure is -EBADMSG. */
		CHECK(!blob_parses(&file));
	}
}

NEU_TEST(upscaler_rejects_damaged_weights)
{
	struct neu_blob bytes __cleanup(neu_blob_free) = {};
	struct neu_ratio ratio;
	size_t i;

	for (i = 0; i < ARRAY_SIZE(ratios); i++) {
		struct neu_blob file __cleanup(neu_blob_free) =
			zeros(ratios[i]);

		CHECK(parses(neu_blob_bytes(&file), &ratio));
		CHECK(neu_ratio_equal(ratio, ratios[i]));
	}
	bytes = zeros((struct neu_ratio){ 3, 2 });
	CHECK(!parses(neu_bytes(bytes.data, bytes.len - 4), NULL));
	bytes.data[100] ^= 1;
	CHECK(!blob_parses(&bytes));
	bytes.data[100] ^= 1;
	/* Refused as ratios. */
	CHECK(parses_as(&bytes, 3, 2));
	CHECK(!parses_as(&bytes, 3, 0));
	CHECK(!parses_as(&bytes, 3, 3));
	CHECK(!parses_as(&bytes, 3, 4));
	/* A file whose ratio disagrees with its length. */
	CHECK(!parses_as(&bytes, 5, 2));
	CHECK(!parses_as(&bytes, 3, 1));
	check_ratios_that_are_refused();
	check_weights_that_are_refused();
	CHECK(!parses(neu_bytes("NEUU", 4), NULL));
}

NEU_TEST(weights_from_before_the_rename_still_load)
{
	/* "NTU1", then a whole factor as a u32. */
	struct neu_blob bytes __cleanup(neu_blob_free) =
		zeros((struct neu_ratio){ 5, 1 });
	struct neu_ratio ratio;

	memcpy(bytes.data, "NTU1", 4);
	put_le_u32(5, bytes.data + 8);
	seal(&bytes);
	CHECK(parses(neu_blob_bytes(&bytes), &ratio));
	CHECK(neu_ratio_equal(ratio, (struct neu_ratio){ 5, 1 }));
}

NEU_TEST(weights_are_checked_without_a_gpu)
{
	/* The player picks a plan by this before it builds a renderer. */
	const struct neu_ratio half_more = { 3, 2 };
	struct neu_blob bytes __cleanup(neu_blob_free) = zeros(half_more);
	char name[NEU_UPSCALE_NAME];
	char path[NEU_PATH];
	struct neu_err err;

	temporary(path);
	if (neu_is_file(path))
		CHECK_OK(neu_remove_file(path, &err), &err);
	CHECK_NE(neu_upscale_validate(path, whole, &err), 0);
	write_blob(path, &bytes);
	CHECK_OK(neu_upscale_validate(path, half_more, &err), &err);
	CHECK_EQ(neu_upscale_validate(path, whole, &err), -EINVAL);
	CHECK_STREQ(err.msg,
		    "Upscaler weights are for 1.5x, and this frame needs 3x");
	bytes.data[bytes.len - 1] ^= 1;
	write_blob(path, &bytes);
	CHECK_NE(neu_upscale_validate(path, half_more, &err), 0);
	CHECK_OK(neu_remove_file(path, &err), &err);
	neu_upscale_weights_file(name, whole);
	CHECK_STREQ(name, "upscale-02/x3.neuu");
	neu_upscale_weights_file(name, (struct neu_ratio){ 15, 8 });
	CHECK_STREQ(name, "upscale-02/x15-8.neuu");
}

NEU_TEST(weights_loaded_again_take_no_more_memory)
{
	struct neu_blob other __cleanup(neu_blob_free) =
		zeros((struct neu_ratio){ 5, 1 });
	struct neu_blob fitting __cleanup(neu_blob_free) = zeros(whole);
	struct neu_upscale_chain chain;
	char path[NEU_PATH];
	struct neu_gpu gpu;
	struct neu_err err;
	u32 before;

	compile(&gpu);
	CHECK_OK(neu_upscale_chain_create(&chain, &gpu,
					  neu_scale_plan(NEU_TIER_LOW), &err),
		 &err);
	temporary(path);
	/*
	 * Weights for another tier's ratio are refused before anything is made.
	 */
	before = alloc(&gpu, 16);
	write_blob(path, &other);
	CHECK_NE(neu_upscale_chain_load(&chain, &gpu, path, &err), 0);
	CHECK_EQ(alloc(&gpu, 16), before + 1);
	write_blob(path, &fitting);
	CHECK_OK(neu_upscale_chain_load(&chain, &gpu, path, &err), &err);
	before = alloc(&gpu, 16);
	CHECK_OK(neu_upscale_chain_load(&chain, &gpu, path, &err), &err);
	CHECK_EQ(alloc(&gpu, 16), before + 1);
	CHECK_OK(neu_remove_file(path, &err), &err);
	neu_upscale_chain_destroy(&chain);
	neu_gpu_destroy(&gpu);
}

/* The frame of zero_network_is_bilinear. */
enum { WIDE = 128, HIGH = 72 };

/* The frame as the GPU holds it, in halfs. */
static float pixel_at(const u8 *frame, size_t x, size_t y, size_t k)
{
	return half_to_float(get_le_u16(frame + ((y * WIDE + x) * 4 + k) * 2));
}

/* What bilinear filtering gives for a channel of an output pixel. */
static float bilinear(const u8 *frame, float ratio, size_t x, size_t y,
		      size_t k)
{
	const float fx = clamp(((float)x + 0.5F) / ratio - 0.5F, 0.0F,
			       (float)(WIDE - 1));
	const float fy = clamp(((float)y + 0.5F) / ratio - 0.5F, 0.0F,
			       (float)(HIGH - 1));
	const size_t ax = (size_t)fx;
	const size_t ay = (size_t)fy;
	const size_t bx = min_t(size_t, ax + 1, WIDE - 1);
	const size_t by = min_t(size_t, ay + 1, HIGH - 1);
	const float tx = fx - (float)ax;
	const float ty = fy - (float)ay;
	const float top =
		pixel_at(frame, ax, ay, k) +
		(pixel_at(frame, bx, ay, k) - pixel_at(frame, ax, ay, k)) * tx;
	const float bottom =
		pixel_at(frame, ax, by, k) +
		(pixel_at(frame, bx, by, k) - pixel_at(frame, ax, by, k)) * tx;

	return clamp(top + (bottom - top) * ty, 0.0F, 1.0F) * 255.0F;
}

NEU_TEST(zero_network_is_bilinear)
{
	/* At a fractional ratio a tile is den x den frame pixels. */
	static const struct neu_ratio some[] = { { 3, 1 }, { 5, 1 }, { 3, 2 } };
	const struct neu_extent extent = { WIDE, HIGH };
	struct neu_upscale_learned learned;
	struct neu_upscale_model model;
	size_t width, height, wrong, x, y, k, i;
	u32 frame, motion, rgb;
	struct neu_gpu gpu;
	float expected;
	const u8 *out;

	compile(&gpu);
	frame = alloc(&gpu, WIDE * HIGH * 8);
	motion = alloc(&gpu, WIDE * HIGH * 8);
	for (y = 0; y < HIGH; y++) {
		for (x = 0; x < WIDE; x++)
			put_pixel(&gpu, frame, y * WIDE + x,
				  (const float[3]){
					  0.1F + 0.006F * (float)x +
						  0.002F * (float)y,
					  (float)((x * 7 + y * 3) % 11) / 10.0F,
					  (float)(y % 2) });
	}
	for (i = 0; i < ARRAY_SIZE(some); i++) {
		model = load(&gpu, zeros(some[i]));
		learned = create(&gpu, extent, some[i]);
		width = WIDE / some[i].den * some[i].num;
		height = HIGH / some[i].den * some[i].num;
		rgb = alloc(&gpu, width * height * 3);
		memset(neu_gpu_data(&gpu, rgb), 7, width * height * 3);
		run(&gpu, &learned, &model, frame, motion, rgb, false);
		out = neu_gpu_data(&gpu, rgb);
		wrong = 0;
		for (y = 0; y < height; y++) {
			for (x = 0; x < width; x++) {
				for (k = 0; k < 3; k++) {
					expected = bilinear(
						neu_gpu_data(&gpu, frame),
						neu_ratio_value(some[i]), x, y,
						k);
					/*
					 * Half arithmetic on the GPU: one step
					 * either way.
					 */
					wrong += fabsf((float)out[(y * width +
								   x) * 3 +
								  k] -
						       expected) > 1.0F;
				}
			}
		}
		CHECK_EQ(wrong, 0);
	}
	neu_gpu_destroy(&gpu);
}

/* The red bias of head n is n + 1 steps of the output, and all else is 0. */
static float level_of_head(size_t i, const void *ctx)
{
	const struct neu_ratio *ratio = ctx;
	const struct neu_upscale_shape s = neu_upscale_shape(*ratio);
	const size_t start = neu_upscale_conv(s) + neu_upscale_mix(s);
	const size_t at = i - start;
	const size_t head = at / neu_upscale_head(s);

	if (i < start || head >= (size_t)ratio->num * ratio->num ||
	    at % neu_upscale_head(s) != (size_t)s.hidden * NEU_UPSCALE_HEAD)
		return 0.0F;
	return (float)(head + 1) / 255.0F;
}

NEU_TEST(every_phase_has_its_own_head)
{
	/*
	 * Each head adds a level of its own to a black frame, so the output
	 * shows which head each pixel took.
	 */
	const struct neu_extent extent = { 1024, 576 };
	struct neu_upscale_learned learned;
	struct neu_upscale_model model;
	size_t width, height, wrong, num, x, y, i;
	u32 frame, motion, rgb;
	struct neu_gpu gpu;
	const u8 *out;

	compile(&gpu);
	frame = alloc(&gpu, (size_t)neu_extent_pixels(extent) * 8);
	motion = alloc(&gpu, (size_t)neu_extent_pixels(extent) * 8);
	for (i = 0; i < ARRAY_SIZE(ratios); i++) {
		num = ratios[i].num;
		model = load(&gpu,
			     make_file(ratios[i], level_of_head, &ratios[i]));
		learned = create(&gpu, extent, ratios[i]);
		width = extent.width / ratios[i].den * num;
		height = extent.height / ratios[i].den * num;
		rgb = alloc(&gpu, width * height * 3);
		run(&gpu, &learned, &model, frame, motion, rgb, false);
		out = neu_gpu_data(&gpu, rgb);
		wrong = 0;
		for (y = 0; y < height; y++) {
			for (x = 0; x < width; x++)
				wrong += out[(y * width + x) * 3] !=
					 y % num * num + x % num + 1;
		}
		CHECK_EQ(wrong, 0);
	}
	neu_gpu_destroy(&gpu);
}

/* Five rows of cases, each over every byte value of the frame below. */
enum { ROWS = 5, LAYER_W = NEU_OUTPUT_WIDTH, LAYER_H = NEU_OUTPUT_HEIGHT };

/* The light and coverage of the weapon layer in column @x of a row. */
static void layer_color(float out[4], u32 row, u32 x)
{
	static const float cases[ROWS][4] = {
		/* Empty. */
		{ 0.0F, 0.0F, 0.0F, 0.0F },
		/* A half's smallest step of light. */
		{ 6.0e-8F, 0.0F, 0.0F, 0.0F },
		/* Opaque, colour per column. */
		{ 0.0F, 0.0F, 0.0F, 1.0F },
		/* Additive flash, per column. */
		{ 0.0F, 0.0F, 0.0F, 0.0F },
		/* Half-covered black. */
		{ 0.0F, 0.0F, 0.0F, 0.5F },
	};

	memcpy(out, cases[row], sizeof(cases[row]));
	if (row == 2 || row == 3) {
		out[0] = (float)x / 32.0F;
		out[1] = (float)(255 - x) / 32.0F;
		out[2] = 0.5F * ((float)x / 32.0F);
	}
}

/* A channel of the frame below in column @x. */
static u8 below_at(u32 x, u32 k)
{
	return (u8)(k == 1 ? 255 - x : x);
}

/* The byte the layer should give there. @fg is its pixel in halfs. */
static u8 blended(const u8 *fg, u32 row, u32 x, u32 k)
{
	const double ux = ((double)x + 0.5) / LAYER_W * 2.0 - 1.0;
	const double uy = ((double)row + 0.5) / LAYER_H * 2.0 - 1.0;
	const double vignette = 1.03 - 0.12 * (ux * ux + uy * uy);
	const double light = (double)half_to_float(get_le_u16(fg + k * 2));
	const double alpha = (double)half_to_float(get_le_u16(fg + 3 * 2));
	const u8 before = below_at(x, k);
	const double below = uncurve(pow((double)before / 255.0, 2.2));

	if (row == 0)
		return before;
	return display(light * vignette + below * (1.0 - alpha));
}

/* Compile the kernel, which needs the renderer's source, and run it once. */
static void draw_layer(struct neu_gpu *gpu, u32 *rgb, const u8 *halfs)
{
	static const enum neu_kernel kernels[] = { NEU_KERNEL_frameWeapon };
	const struct neu_extent low = neu_scale_world(NEU_TIER_LOW);
	char *source __free(free) = neu_practice_shader_source(low, low);
	MTLTextureDescriptor *desc;
	mtl_texture_t layer;
	struct neu_pass pass;
	struct neu_err err;
	u32 row, x, k;

	CHECK_OK(neu_gpu_compile(gpu, neu_bytes(source, strlen(source)),
				 kernels, ARRAY_SIZE(kernels), &err),
		 &err);
	*rgb = alloc(gpu, LAYER_W * LAYER_H * 3);
	for (row = 0; row < ROWS; row++) {
		for (x = 0; x < 256; x++) {
			for (k = 0; k < 3; k++)
				neu_gpu_data(
					gpu,
					*rgb)[(row * LAYER_W + x) * 3 + k] =
					below_at(x, k);
		}
	}
	desc = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
					     width:LAYER_W
					    height:LAYER_H
					 mipmapped:NO];
	desc.storageMode = MTLStorageModeShared;
	desc.usage = MTLTextureUsageShaderRead;
	layer = [gpu->device newTextureWithDescriptor:desc];
	CHECK(layer);
	[layer replaceRegion:MTLRegionMake2D(0, 0, LAYER_W, LAYER_H)
		 mipmapLevel:0
		   withBytes:halfs
		 bytesPerRow:LAYER_W * 8];
	CHECK_OK(neu_gpu_begin(&pass, gpu, &err), &err);
	neu_upscale_overlay(gpu, pass.enc, layer, *rgb);
	CHECK_OK(neu_gpu_finish(NULL, pass.cmd, pass.enc, &err), &err);
	[layer release];
}

NEU_TEST(weapon_layer_blends_in_hdr)
{
	/*
	 * frameWeapon over a known frame: an empty layer leaves every byte, a
	 * negligible one undoes and redoes the curve, an opaque one draws
	 * exactly what composite would, and flash and half-covered pixels blend
	 * in HDR.
	 */
	u8 *halfs __free(free) = neu_zalloc_array(LAYER_W * LAYER_H, 8);
	size_t off[ROWS] = {};
	size_t far[ROWS] = {};
	struct neu_bytes out;
	struct neu_gpu gpu;
	float color[4];
	u32 row, x, k, rgb;
	size_t at, i;
	u8 want, got;

	for (row = 0; row < ROWS; row++) {
		for (x = 0; x < 256; x++) {
			layer_color(color, row, x);
			at = (size_t)(row * LAYER_W + x) * 8;
			for (k = 0; k < 4; k++)
				put_le_u16(half_from_float(color[k]),
					   halfs + at + k * 2);
		}
	}
	draw_layer(&gpu, &rgb, halfs);
	out = neu_gpu_bytes(&gpu, rgb);
	for (row = 0; row < ROWS; row++) {
		for (x = 0; x < 256; x++) {
			at = row * LAYER_W + x;
			for (k = 0; k < 3; k++) {
				want = blended(halfs + at * 8, row, x, k);
				got = out.data[at * 3 + k];
				off[row] += got != want;
				far[row] += abs_diff_u32(got, want) > 1;
			}
		}
		pr_err("weapon layer case %u: %zu of 768 bytes off by one, %zu by more",
		       row, off[row] - far[row], far[row]);
	}
	/* Untouched bytes stay exact; the rest round like the curve itself. */
	CHECK_EQ(off[0], 0);
	for (row = 1; row < ROWS; row++)
		CHECK_EQ(far[row], 0);
	/* The rest of the frame was empty and stays zero. */
	for (i = ROWS * LAYER_W * 3; i < out.len; i++)
		CHECK_EQ(out.data[i], 0);
	neu_gpu_destroy(&gpu);
}

NEU_TEST(history_comes_from_where_the_surface_was)
{
	/* Full trust: the blend's bias is large and nothing else counts. */
	const struct bad_weight trust = { neu_upscale_weights(whole) - 1,
					  12.0F };
	const size_t size = OUT_W * OUT_H * 3;
	u8 *first __free(free) = neu_alloc(size);
	struct neu_upscale_learned learned;
	struct neu_upscale_model model;
	u32 frame, motion, rgb;
	struct neu_gpu gpu;
	size_t wrong = 0;
	size_t moved = 0;
	const u8 *out;
	size_t x, y, i;
	float g;

	compile(&gpu);
	model = load(&gpu, make_file(whole, only, &trust));
	learned = create(&gpu, frame_extent, whole);
	frame = alloc(&gpu, PIXELS * 8);
	motion = alloc(&gpu, PIXELS * 8);
	rgb = alloc(&gpu, size);
	for (y = 0; y < FRAME_H; y++) {
		for (x = 0; x < FRAME_W; x++) {
			g = gradient(x, y);
			put_pixel(&gpu, frame, y * FRAME_W + x,
				  (const float[3]){ g, g, g });
		}
	}
	run(&gpu, &learned, &model, frame, motion, rgb, false);
	out = neu_gpu_data(&gpu, rgb);
	memcpy(first, out, size);
	/*
	 * The surface at each pixel was one output pixel to the right a frame
	 * ago. That stays inside the colour box of its frame pixel, so the
	 * clamp leaves it alone and the gradient shows the direction.
	 */
	for (i = 0; i < PIXELS; i++)
		put_le_u16(HALF_ONE, neu_gpu_data(&gpu, motion) + i * 8);
	run(&gpu, &learned, &model, frame, motion, rgb, true);
	for (y = 3; y + 3 < OUT_H; y++) {
		for (x = 3; x + 6 < OUT_W; x++) {
			i = (y * OUT_W + x) * 3;
			wrong += abs_diff_u32(out[i], first[i + 3]) > 1;
			moved += out[i] != first[i];
		}
	}
	CHECK_EQ(wrong, 0);
	CHECK_GT(moved, 0);
	neu_gpu_destroy(&gpu);
}

static void check_plan(struct neu_gpu *gpu, struct neu_plan plan, bool fx)
{
	const bool platform = plan.upscaler == NEU_UPSCALER_PLATFORM && fx;
	struct neu_upscale_chain *chain;
	float room[NEU_PARAMS];
	struct neu_viewmodel vm;
	struct neu_err err;

	CHECK(neu_scale_valid(plan));
	neu_practice_room_params(room);
	CHECK_OK(neu_viewmodel_load(&vm, gpu, room, plan, &err), &err);
	CHECK_EQ(neu_viewmodel_metal_fx(&vm), platform && !plan.full_frame);
	chain = neu_viewmodel_chain(&vm);
	CHECK_EQ(chain != NULL,
		 plan.full_frame || plan.upscaler == NEU_UPSCALER_LEARNED);
	if (chain) {
		CHECK_EQ(neu_upscale_chain_has_platform(chain), platform);
		CHECK_EQ(chain->upscaler, platform ? NEU_UPSCALER_PLATFORM :
						     NEU_UPSCALER_BILINEAR);
		CHECK_EQ(neu_upscale_chain_use(chain, NEU_UPSCALER_PLATFORM,
					       &err) == 0,
			 platform);
	}
	neu_viewmodel_destroy(&vm);
}

NEU_TEST(only_a_platform_plan_creates_metal_fx)
{
	/*
	 * A plan that asks for bilinear or the learned upscaler never builds
	 * MetalFX, for the world pass alone or for a full frame; one that asks
	 * for the platform scaler gets it wherever the device has it. The
	 * learned upscaler finishes in the chain either way.
	 */
	static const enum neu_upscaler upscalers[] = { NEU_UPSCALER_BILINEAR,
						       NEU_UPSCALER_PLATFORM,
						       NEU_UPSCALER_LEARNED };
	const enum neu_kernel *kernels;
	struct neu_extent world;
	struct neu_gpu gpu;
	struct neu_err err;
	u32 full, i;
	size_t nr;
	bool fx;

	kernels = neu_practice_kernels(&nr);
	for (full = 0; full < 2; full++) {
		world = neu_scale_world(full ? NEU_TIER_LOW : NEU_TIER_MEDIUM);

		char *source __free(free) = neu_practice_shader_source(
			world, full ? world : neu_output);

		CHECK_OK(neu_gpu_compile(&gpu,
					 neu_bytes(source, strlen(source)),
					 kernels, nr, &err),
			 &err);
		fx = [MTLFXSpatialScalerDescriptor supportsDevice:gpu.device];
		for (i = 0; i < ARRAY_SIZE(upscalers); i++)
			check_plan(&gpu,
				   (struct neu_plan){ .world = world,
						      .full_frame = full,
						      .upscaler =
							      upscalers[i] },
				   fx);
		neu_gpu_destroy(&gpu);
	}
}

/* A file that must be there, to free. */
static struct neu_blob read_all(const char *path)
{
	struct neu_blob blob;
	struct neu_err err;

	CHECK_OK(neu_read_file(&blob, path, &err), &err);
	return blob;
}

/* Fill a buffer from "<folder>/<number>.<kind>". */
static void fill_from(struct neu_gpu *gpu, u32 id, const char *folder, u32 t,
		      const char *kind)
{
	struct neu_blob file __cleanup(neu_blob_free) = {};
	char path[NEU_PATH];

	neu_scnprintf(path, sizeof(path), "%s/%u.%s", folder, t, kind);
	file = read_all(path);
	CHECK_EQ(file.len, neu_gpu_len(gpu, id));
	memcpy(neu_gpu_data(gpu, id), file.data, file.len);
}

/* How far an image is from the reference's. */
struct difference {
	/* The mean over the bytes, and how many are off by more than 4. */
	double mean;
	size_t far;
};

static struct difference compare(struct neu_bytes image, const char *path)
{
	struct neu_blob expected __cleanup(neu_blob_free) = read_all(path);
	struct difference out = {};
	double sum = 0.0;
	size_t i;
	u32 d;

	CHECK_EQ(expected.len, image.len);
	for (i = 0; i < image.len; i++) {
		d = abs_diff_u32(image.data[i], expected.data[i]);
		sum += (double)d;
		out.far += d > 4;
	}
	out.mean = sum / (double)image.len;
	return out;
}

static void compare_ratio(struct neu_gpu *gpu, struct neu_ratio ratio)
{
	struct neu_blob shape __cleanup(neu_blob_free) = {};
	struct neu_upscale_learned learned;
	struct neu_upscale_model model;
	struct difference difference;
	char name[NEU_UPSCALE_NAME];
	u32 frame, motion, rgb, t;
	struct neu_extent extent;
	char folder[NEU_PATH];
	char path[NEU_PATH];
	size_t pixels, output;
	struct neu_err err;

	neu_upscale_weights_file(name, ratio);
	neu_scnprintf(path, sizeof(path), "%s/arena/%s", neu_test_local_dir(),
		      name);
	CHECK_OK(neu_upscale_model_load(&model, gpu, path, &err), &err);
	CHECK(neu_ratio_equal(model.ratio, ratio));
	*strrchr(name, '.') = '\0';
	neu_scnprintf(folder, sizeof(folder), "%s/arena/%s-check",
		      neu_test_local_dir(), name);
	neu_scnprintf(path, sizeof(path), "%s/shape", folder);
	shape = read_all(path);
	CHECK_GE(shape.len, 6);
	extent.width = get_le_u16(shape.data);
	extent.height = get_le_u16(shape.data + 2);
	pixels = neu_extent_pixels(extent);
	output = pixels / (ratio.den * ratio.den) * ratio.num * ratio.num;
	learned = create(gpu, extent, ratio);
	frame = alloc(gpu, pixels * 8);
	motion = alloc(gpu, pixels * 8);
	rgb = alloc(gpu, output * 3);
	for (t = 0; t < get_le_u16(shape.data + 4); t++) {
		fill_from(gpu, frame, folder, t, "frame");
		fill_from(gpu, motion, folder, t, "motion");
		run(gpu, &learned, &model, frame, motion, rgb, t > 0);
		neu_scnprintf(path, sizeof(path), "%s/%u.rgb", folder, t);
		difference = compare(neu_gpu_bytes(gpu, rgb), path);
		pr_err("Metal vs MLX %.3fx frame %u: %.4f / 255, %zu values off by more than 4",
		       (double)neu_ratio_value(ratio), t, difference.mean,
		       difference.far);
		/*
		 * Half precision on the GPU, float32 in MLX, through a
		 * recurrence.
		 */
		CHECK_LT(difference.mean, 0.35);
		CHECK_LT((double)difference.far, 1e-3 * (double)(output * 3));
	}
}

NEU_TEST_IGNORED(upscaler_matches_mlx)
{
	/*
	 * Requires Metal and the trained weights with the MLX outputs that
	 * research/arena/temporal_upscale.py exports next to them: per ratio, a
	 * few frames of inputs and the RGB24 the reference computed.
	 */
	struct neu_gpu gpu;
	size_t i;

	compile(&gpu);
	for (i = 0; i < ARRAY_SIZE(ratios); i++)
		compare_ratio(&gpu, ratios[i]);
	neu_gpu_destroy(&gpu);
}

/* A file of arena/framegen-02. */
static void framegen_path(char path[NEU_PATH], const char *name)
{
	neu_scnprintf(path, NEU_PATH, "%s/arena/framegen-02/%s",
		      neu_test_local_dir(), name);
}

static u32 framegen_load(struct neu_gpu *gpu, const char *name, size_t size)
{
	char path[NEU_PATH];
	struct neu_err err;
	u32 id;

	framegen_path(path, name);
	CHECK_OK(neu_gpu_load(&id, gpu, path, size, &err), &err);
	return id;
}

NEU_TEST_IGNORED(generator_matches_mlx)
{
	/*
	 * Requires Metal and research/arena/frame_generation.py's export.
	 */
	const size_t output = (size_t)NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT * 3;
	const struct neu_extent extent = { 640, 360 };
	struct neu_generator generator;
	struct difference difference;
	u32 prev, next, motion, out;
	char path[NEU_PATH];
	struct neu_pass pass;
	struct neu_gpu gpu;
	struct neu_err err;

	compile(&gpu);
	framegen_path(path, "generator.neug");
	CHECK_OK(neu_generator_load(&generator, &gpu, path, &err), &err);
	prev = framegen_load(&gpu, "check/prev.rgb", output);
	next = framegen_load(&gpu, "check/next.rgb", output);
	motion = framegen_load(&gpu, "check/motion",
			       (size_t)neu_extent_pixels(extent) * 8);
	out = alloc(&gpu, output);
	CHECK_OK(neu_gpu_begin(&pass, &gpu, &err), &err);
	neu_generator_encode(&generator, &gpu, pass.enc, prev, next, motion,
			     extent, 3, out);
	CHECK_OK(neu_gpu_finish(NULL, pass.cmd, pass.enc, &err), &err);
	framegen_path(path, "check/expected.rgb");
	difference = compare(neu_gpu_bytes(&gpu, out), path);
	pr_err("Metal vs MLX frame generation: %.4f / 255, %zu values off by more than 4",
	       difference.mean, difference.far);
	CHECK_LT(difference.mean, 0.2);
	CHECK_LT((double)difference.far, 1e-4 * (double)output);
	neu_gpu_destroy(&gpu);
}

static int by_value(const void *a, const void *b)
{
	const double *left = a;
	const double *right = b;

	return (*left > *right) - (*left < *right);
}

NEU_TEST_IGNORED(upscaler_cost)
{
	/*
	 * GPU time of the learned upscaler alone, at every tier's ratio, on a
	 * frame of noise: per-pixel work does not depend on the content.
	 */
	enum { SKIPPED = 20, TIMED = 200 };
	struct neu_upscale_learned learned;
	struct neu_upscale_model model;
	struct neu_extent extent;
	u32 frame, motion, rgb;
	double times[TIMED];
	struct neu_gpu gpu;
	double seconds;
	size_t pixels;
	size_t i, k, n;
	float noise;

	compile(&gpu);
	for (i = 0; i < ARRAY_SIZE(ratios); i++) {
		extent.width = (u16)(1920 / ratios[i].num * ratios[i].den);
		extent.height = (u16)(1080 / ratios[i].num * ratios[i].den);
		pixels = neu_extent_pixels(extent);
		model = load(&gpu, zeros(ratios[i]));
		learned = create(&gpu, extent, ratios[i]);
		frame = alloc(&gpu, pixels * 8);
		motion = alloc(&gpu, pixels * 8);
		rgb = alloc(&gpu, (size_t)neu_extent_pixels(neu_output) * 3);
		for (n = 0; n < pixels * 4; n++) {
			noise = (float)(n * 7919 % 1000) / 1000.0F;
			put_le_u16(half_from_float(noise),
				   neu_gpu_data(&gpu, frame) + 2 * n);
		}
		for (k = 0; k < SKIPPED + TIMED; k++) {
			seconds = run(&gpu, &learned, &model, frame, motion,
				      rgb, k > 0);
			if (k >= SKIPPED)
				times[k - SKIPPED] = seconds * 1e3;
		}
		qsort(times, TIMED, sizeof(*times), by_value);
		pr_err("NEUU %.3fx (%ux%u -> 1920x1080): median %.3f ms, p95 %.3f ms",
		       (double)neu_ratio_value(ratios[i]), extent.width,
		       extent.height, times[TIMED / 2],
		       times[TIMED * 95 / 100]);
	}
	neu_gpu_destroy(&gpu);
}
