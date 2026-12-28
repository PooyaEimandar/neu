/*
 * What a session loads through the GPU layer, and the passes that use it, on a
 * real device: textures, private buffers, pipelines, targets and the scaler.
 */
#include "shaders.h"

#include "neu/base/half.h"
#include "test.h"

static const enum neu_kernel scale[] = { NEU_KERNEL_scale };
static const enum neu_kernel both[] = { NEU_KERNEL_scale, NEU_KERNEL_fill };

static void open_gpu(struct neu_gpu *gpu, struct neu_bytes source,
		     const enum neu_kernel *kernels, size_t nr)
{
	struct neu_err err;

	CHECK_OK(neu_gpu_compile(gpu, source, kernels, nr, &err), &err);
}

/* Create it and fill its largest levels. */
static void load(neu_texture_t *out, const struct neu_gpu *gpu, neu_blit_t blit,
		 const struct neu_texture_desc *desc, u32 levels,
		 struct neu_bytes data)
{
	struct neu_err err;

	CHECK_OK(neu_texture_create(out, gpu, desc, &err), &err);
	CHECK_OK(neu_texture_fill(*out, gpu, blit, desc, levels, data, &err),
		 &err);
}

/* An ASTC block of one grey: its header, then RGBA as UNORM16. */
static void put_block(u8 out[16], u8 grey)
{
	static const u8 plain[8] = { 0xfc, 0xfd, 0xff, 0xff,
				     0xff, 0xff, 0xff, 0xff };

	memcpy(out, plain, sizeof(plain));
	memset(out + sizeof(plain), grey, 8);
}

NEU_TEST(a_texture_holds_each_level_of_each_layer)
{
	enum { LARGE = 4 * 4 * 4, SMALL = 2 * 2 * 4 };
	const struct neu_texture_desc layers = {
		.what = "Layers",
		.shape = NEU_SHAPE_ARRAY,
		.format = NEU_FORMAT_RGBA8,
		.use = NEU_USE_SAMPLE | NEU_USE_TARGET | NEU_USE_SRGB_VIEW,
		.width = 4,
		.height = 4,
		.depth = 2,
	};
	/* Its last blocks lie partly outside. */
	const struct neu_texture_desc blocks = {
		.what = "Blocks",
		.format = NEU_FORMAT_ASTC_6X6,
		.use = NEU_USE_SAMPLE,
		.levels = 1,
		.width = 10,
		.height = 10,
	};
	neu_texture_t array, view, astc = NULL;
	u8 bytes[2 * (LARGE + SMALL)];
	u8 packed[4][16];
	struct neu_pass pass;
	struct neu_gpu gpu;
	struct neu_err err;
	float out[8][4];
	neu_blit_t blit;
	u32 id, i;

	for (i = 0; i < 2; i++) {
		memset(bytes + i * LARGE, 51 * (s32)(i + 1), LARGE);
		memset(bytes + 2 * LARGE + i * SMALL, 51 * (s32)(i + 3), SMALL);
	}
	for (i = 0; i < 4; i++)
		put_block(packed[i], (u8)(51 * (i + 1)));
	open_gpu(&gpu, neu_embedded_texels_metal(), scale, ARRAY_SIZE(scale));
	CHECK_OK(neu_gpu_alloc(&id, &gpu, sizeof(out), &err), &err);
	CHECK_OK(neu_gpu_command(&pass.cmd, &gpu, &err), &err);
	blit = neu_blit_begin(pass.cmd);
	load(&array, &gpu, blit, &layers, 2, neu_bytes(bytes, sizeof(bytes)));
	/* The two levels that were given, and the one below. */
	CHECK_EQ(levels_of(array), 3);
	if (neu_gpu_has_astc(&gpu))
		load(&astc, &gpu, blit, &blocks, 1,
		     neu_bytes(packed, sizeof(packed)));
	neu_blit_end(blit);
	CHECK_OK(neu_texture_srgb(&view, array, &err), &err);
	pass.enc = neu_compute_begin(pass.cmd);
	neu_compute_texture(pass.enc, 0, array);
	neu_compute_texture(pass.enc, 1, view);
	neu_compute_texture(pass.enc, 2, astc);
	/* A slot may stay empty when the arguments say so. */
	neu_gpu_run(&gpu, pass.enc, NEU_KERNEL_scale, NEU_BUFFERS(id),
		    NEU_ARGS(astc != NULL), 1, 1, 1);
	CHECK_OK(neu_gpu_finish(NULL, pass.cmd, pass.enc, &err), &err);
	CHECK_OK(neu_gpu_read(out, &gpu, id, sizeof(out), &err), &err);
	for (i = 0; i < 4; i++)
		CHECK_NEAR(out[i][0], 0.2F * (float)(i + 1), 1e-5F);
	CHECK_NEAR(out[5][0], 0.1329F, 1e-3F);
	CHECK_NEAR(out[5][3], 0.4F, 1e-5F);
	if (astc) {
		CHECK_NEAR(out[6][0], 0.2F, 1e-3F);
		CHECK_NEAR(out[7][0], 0.8F, 1e-3F);
	}
	neu_texture_release(astc);
	neu_texture_release(view);
	neu_texture_release(array);
	neu_gpu_destroy(&gpu);
}

NEU_TEST(smaller_levels_hold_the_mean_of_the_light)
{
	/* Both hold the bytes 0 and 255: as light, or as they are. */
	static const enum neu_format formats[] = { NEU_FORMAT_RGBA8_SRGB,
						   NEU_FORMAT_RGBA8 };
	struct neu_texture_desc desc = {
		.what = "Stripes",
		.shape = NEU_SHAPE_ARRAY,
		.use = NEU_USE_SAMPLE,
		.width = 4,
		.height = 4,
		.depth = 2,
	};
	u8 stripes[2][4][4][4];
	neu_texture_t texture;
	struct neu_pass pass;
	struct neu_gpu gpu;
	struct neu_err err;
	float out[8][4];
	neu_blit_t blit;
	u32 id, i;

	for (i = 0; i < sizeof(stripes); i++)
		((u8 *)stripes)[i] = i / 4 % 2 ? 255 : 0;
	open_gpu(&gpu, neu_embedded_texels_metal(), scale, ARRAY_SIZE(scale));
	CHECK_OK(neu_gpu_alloc(&id, &gpu, sizeof(out), &err), &err);
	for (i = 0; i < ARRAY_SIZE(formats); i++) {
		desc.format = formats[i];
		CHECK_OK(neu_gpu_command(&pass.cmd, &gpu, &err), &err);
		blit = neu_blit_begin(pass.cmd);
		load(&texture, &gpu, blit, &desc, 1,
		     neu_bytes(stripes, sizeof(stripes)));
		neu_blit_mips(blit, texture);
		neu_blit_end(blit);
		pass.enc = neu_compute_begin(pass.cmd);
		neu_compute_texture(pass.enc, 0, texture);
		neu_compute_texture(pass.enc, 1, texture);
		neu_gpu_run(&gpu, pass.enc, NEU_KERNEL_scale, NEU_BUFFERS(id),
			    NEU_ARGS(0), 1, 1, 1);
		CHECK_OK(neu_gpu_finish(NULL, pass.cmd, pass.enc, &err), &err);
		CHECK_OK(neu_gpu_read(out, &gpu, id, sizeof(out), &err), &err);
		/* The one texel of the last level, in the second layer. */
		CHECK_NEAR(out[4][0], 0.5F, 5e-3F);
		CHECK_NEAR(out[4][3], 0.5F, 5e-3F);
		neu_texture_release(texture);
	}
	neu_gpu_destroy(&gpu);
}

NEU_TEST(the_whole_chain_ends_at_one_texel)
{
	static const struct {
		enum neu_shape shape;
		u32 width, height, depth;
		u32 levels;
	} cases[] = {
		{ NEU_SHAPE_2D, 8, 2, 0, 4 },
		/* Every level has all layers, but only half of the depth. */
		{ NEU_SHAPE_ARRAY, 4, 4, 64, 3 },
		{ NEU_SHAPE_3D, 4, 4, 64, 7 },
		{ NEU_SHAPE_CUBE, 4, 4, 0, 3 },
	};
	struct neu_texture_desc desc = { .what = "Chain",
					 .format = NEU_FORMAT_RGBA8,
					 .use = NEU_USE_SAMPLE };
	neu_texture_t texture;
	struct neu_gpu gpu;
	struct neu_err err;
	size_t i;

	open_gpu(&gpu, neu_embedded_texels_metal(), scale, ARRAY_SIZE(scale));
	for (i = 0; i < ARRAY_SIZE(cases); i++) {
		desc.shape = cases[i].shape;
		desc.width = cases[i].width;
		desc.height = cases[i].height;
		desc.depth = cases[i].depth;
		CHECK_OK(neu_texture_create(&texture, &gpu, &desc, &err), &err);
		CHECK_EQ(levels_of(texture), cases[i].levels);
		neu_texture_release(texture);
	}
	neu_gpu_destroy(&gpu);
}

/*
 * Read the first texel of each block of a texture of 2 x 2 blocks, and the last
 * texel of all.
 */
static void read_blocks(float out[5], const struct neu_gpu *gpu,
			enum neu_format format, s32 across, s32 down)
{
	const struct neu_texture_desc desc = {
		.what = "Blocks",
		.format = format,
		.use = NEU_USE_SAMPLE,
		.levels = 1,
		.width = 2 * (u32)across,
		.height = 2 * (u32)down,
	};
	neu_texture_t texture;
	struct neu_pass pass;
	struct neu_err err;
	u8 packed[4][16];
	neu_blit_t blit;
	u32 i;

	for (i = 0; i < 4; i++)
		put_block(packed[i], (u8)(85 * i));
	CHECK_OK(neu_gpu_command(&pass.cmd, gpu, &err), &err);
	blit = neu_blit_begin(pass.cmd);
	load(&texture, gpu, blit, &desc, 1, neu_bytes(packed, sizeof(packed)));
	neu_blit_end(blit);
	pass.enc = neu_compute_begin(pass.cmd);
	neu_compute_texture(pass.enc, 0, texture);
	neu_gpu_run(gpu, pass.enc, NEU_KERNEL_scale, NEU_BUFFERS(0),
		    NEU_ARGS(across, down), 1, 1, 1);
	CHECK_OK(neu_gpu_finish(NULL, pass.cmd, pass.enc, &err), &err);
	CHECK_OK(neu_gpu_read(out, gpu, 0, 5 * sizeof(*out), &err), &err);
	neu_texture_release(texture);
}

NEU_TEST(every_size_of_astc_blocks_is_known)
{
	/* In the order of enum neu_format. */
	static const u8 sizes[][2] = {
		{ 4, 4 },  { 5, 4 },   { 5, 5 },   { 6, 5 },   { 6, 6 },
		{ 8, 5 },  { 8, 6 },   { 8, 8 },   { 10, 5 },  { 10, 6 },
		{ 10, 8 }, { 10, 10 }, { 12, 10 }, { 12, 12 },
	};
	/* The greys 0, 85, 170 and 255, linear and decoded from sRGB. */
	static const float greys[2][4] = { { 0.0F, 0.3333F, 0.6667F, 1.0F },
					   { 0.0F, 0.0908F, 0.4020F, 1.0F } };
	enum neu_format format;
	struct neu_gpu gpu;
	struct neu_err err;
	float out[5];
	u32 id, i, k;

	static_assert(NEU_FORMAT_ASTC_4X4 + 2 * ARRAY_SIZE(sizes) ==
			      NEU_FORMATS,
		      "each size is there, linear and as sRGB");
	open_gpu(&gpu, neu_embedded_blocks_metal(), scale, ARRAY_SIZE(scale));
	CHECK_OK(neu_gpu_alloc(&id, &gpu, sizeof(out), &err), &err);
	for (i = 0; i < 2 * ARRAY_SIZE(sizes) && neu_gpu_has_astc(&gpu); i++) {
		format = (enum neu_format)(NEU_FORMAT_ASTC_4X4 + i);
		read_blocks(out, &gpu, format, sizes[i / 2][0],
			    sizes[i / 2][1]);
		for (k = 0; k < 5; k++)
			CHECK_NEAR(out[k], greys[i % 2][min(k, 3U)], 1e-3F);
	}
	neu_gpu_destroy(&gpu);
}

NEU_TEST(a_kernel_writes_a_cube_and_a_volume)
{
	const struct neu_texture_desc desc[] = {
		{ .what = "Sky",
		  .shape = NEU_SHAPE_CUBE,
		  .format = NEU_FORMAT_RGBA16F,
		  .use = NEU_USE_SAMPLE | NEU_USE_WRITE,
		  .width = 4,
		  .height = 4 },
		{ .what = "Volume",
		  .shape = NEU_SHAPE_3D,
		  .format = NEU_FORMAT_R16F,
		  .use = NEU_USE_SAMPLE | NEU_USE_WRITE,
		  .levels = 1,
		  .width = 2,
		  .height = 2,
		  .depth = 3 },
	};
	neu_texture_t textures[2];
	struct neu_pass pass;
	struct neu_gpu gpu;
	struct neu_err err;
	neu_blit_t blit;
	float out[9];
	u32 id, i;

	open_gpu(&gpu, neu_embedded_shapes_metal(), both, ARRAY_SIZE(both));
	CHECK_OK(neu_gpu_alloc(&id, &gpu, sizeof(out), &err), &err);
	for (i = 0; i < 2; i++)
		CHECK_OK(neu_texture_create(&textures[i], &gpu, &desc[i], &err),
			 &err);
	CHECK_EQ(neu_texture_height(textures[1]), 2);
	CHECK_OK(neu_gpu_begin(&pass, &gpu, &err), &err);
	neu_compute_textures(pass.enc, 0, textures, 2);
	neu_gpu_run(&gpu, pass.enc, NEU_KERNEL_fill, NEU_BUFFERS(), NEU_ARGS(),
		    32, 3, 1);
	neu_compute_end(pass.enc);
	blit = neu_blit_begin(pass.cmd);
	neu_blit_mips(blit, textures[0]);
	neu_blit_end(blit);
	pass.enc = neu_compute_begin(pass.cmd);
	neu_compute_textures(pass.enc, 0, textures, 2);
	neu_gpu_run(&gpu, pass.enc, NEU_KERNEL_scale, NEU_BUFFERS(id),
		    NEU_ARGS(), 1, 1, 1);
	CHECK_OK(neu_gpu_finish(NULL, pass.cmd, pass.enc, &err), &err);
	CHECK_OK(neu_gpu_read(out, &gpu, id, sizeof(out), &err), &err);
	for (i = 0; i < 6; i++)
		CHECK_EQ(out[i], (float)i);
	for (i = 0; i < 3; i++)
		CHECK_EQ(out[6 + i], (float)(i + 10));
	for (i = 0; i < 2; i++)
		neu_texture_release(textures[i]);
	neu_gpu_destroy(&gpu);
}

enum { EDGE = 8, CORNERS = NEU_OFFSET_STEP };

/* What the frame below draws with. */
struct scene {
	struct neu_gpu gpu;
	/* fill's, which the GPU keeps to itself. */
	neu_buffer_t corners;
	neu_buffer_t indices;
	neu_fence_t fence;
	/* Constants that paint multiplies with: 0 and 1. */
	neu_texture_t constants[2];
	u32 gain;
	/* Of four samples and resolved, and one of depth alone. */
	neu_texture_t samples, depths, color, shadow;
	neu_target_t target, shadow_target;
	neu_pipeline_t paint, blend, lay, lay_shadow;
	neu_depth_t modes[NEU_DEPTH_MODES];
};

static void create_targets(struct scene *s)
{
	struct neu_texture_desc desc = {
		.what = "Samples",
		.format = NEU_FORMAT_RGBA16F,
		.use = NEU_USE_TARGET,
		.samples = neu_gpu_samples(&s->gpu),
		.levels = 1,
		.width = EDGE,
		.height = EDGE,
	};
	struct neu_target_desc target = {};
	struct neu_err err;

	/* As every Mac has. */
	CHECK_EQ(desc.samples, 4);
	CHECK_OK(neu_texture_create(&s->samples, &s->gpu, &desc, &err), &err);
	desc.format = NEU_FORMAT_DEPTH32F;
	CHECK_OK(neu_texture_create(&s->depths, &s->gpu, &desc, &err), &err);
	desc.samples = 1;
	desc.use |= NEU_USE_SAMPLE;
	CHECK_OK(neu_texture_create(&s->shadow, &s->gpu, &desc, &err), &err);
	desc.format = NEU_FORMAT_RGBA16F;
	CHECK_OK(neu_texture_create(&s->color, &s->gpu, &desc, &err), &err);
	target.depth = s->shadow;
	target.keep_depth = true;
	CHECK_OK(neu_target_create(&s->shadow_target, &s->gpu, &target, &err),
		 &err);
	target.color = s->samples;
	target.resolve = s->color;
	target.depth = s->depths;
	target.keep_depth = false;
	CHECK_OK(neu_target_create(&s->target, &s->gpu, &target, &err), &err);
}

static void create_pipelines(struct scene *s)
{
	struct neu_pipeline_desc desc = {
		.vertex = "cover",
		.fragment = "paint",
		.samples = 4,
		.depths = BIT(NEU_DEPTH_EQUAL),
	};
	struct neu_err err;
	u32 i;

	for (i = 0; i < NEU_DEPTH_MODES; i++)
		CHECK_OK(neu_depth_create(&s->modes[i], &s->gpu,
					  (enum neu_depth_mode)i, &err),
			 &err);
	CHECK_OK(neu_pipeline_create(&s->paint, &s->gpu, &desc, &err), &err);
	desc.blend = NEU_BLEND_OVER;
	desc.depths = BIT(NEU_DEPTH_READ);
	CHECK_OK(neu_pipeline_create(&s->blend, &s->gpu, &desc, &err), &err);
	desc.blend = NEU_BLEND_NO_COLOR;
	desc.depths = BIT(NEU_DEPTH_WRITE);
	CHECK_OK(neu_pipeline_create(&s->lay, &s->gpu, &desc, &err), &err);
	desc = (struct neu_pipeline_desc){ .vertex = "cover",
					   .depths = BIT(NEU_DEPTH_WRITE) };
	CHECK_OK(neu_pipeline_create(&s->lay_shadow, &s->gpu, &desc, &err),
		 &err);
	desc.fragment = "absent";
	CHECK_EQ(neu_pipeline_create(&(neu_pipeline_t){}, &s->gpu, &desc, &err),
		 -EIO);
	CHECK_STREQ(err.msg, "Missing absent shader");
}

static void create_scene(struct scene *s)
{
	const struct neu_texture_desc constant = {
		.what = "Constant",
		.format = NEU_FORMAT_R16F,
		.use = NEU_USE_SAMPLE,
		.width = 1,
		.height = 1,
	};
	/* 1 at the second place that can be bound, after zeros. */
	const float gain[NEU_OFFSET_STEP / sizeof(float) + 1] = {
		[NEU_OFFSET_STEP / sizeof(float)] = 1.0F
	};
	struct neu_err err;
	neu_blit_t blit;
	neu_cmd_t cmd;
	u16 half;
	u32 i;

	open_gpu(&s->gpu, neu_embedded_drawing_metal(), both, ARRAY_SIZE(both));
	CHECK_OK(neu_buffer_create(&s->corners, &s->gpu,
				   CORNERS + 6 * 4 * sizeof(float), &err),
		 &err);
	CHECK_OK(neu_buffer_create(&s->indices, &s->gpu, 6 * sizeof(u32), &err),
		 &err);
	CHECK_OK(neu_fence_create(&s->fence, &s->gpu, &err), &err);
	CHECK_OK(neu_gpu_alloc(&s->gain, &s->gpu, sizeof(gain), &err), &err);
	neu_gpu_write(&s->gpu, s->gain, gain, sizeof(gain));
	CHECK_OK(neu_gpu_command(&cmd, &s->gpu, &err), &err);
	blit = neu_blit_begin(cmd);
	for (i = 0; i < 2; i++) {
		half = half_from_float((float)i);
		load(&s->constants[i], &s->gpu, blit, &constant, 1,
		     neu_bytes(&half, sizeof(half)));
	}
	neu_blit_end(blit);
	neu_cmd_commit(cmd);
	create_targets(s);
	create_pipelines(s);
}

static void destroy_scene(struct scene *s)
{
	u32 i;

	for (i = 0; i < NEU_DEPTH_MODES; i++)
		neu_depth_release(s->modes[i]);
	neu_pipeline_release(s->lay_shadow);
	neu_pipeline_release(s->lay);
	neu_pipeline_release(s->blend);
	neu_pipeline_release(s->paint);
	neu_target_release(s->shadow_target);
	neu_target_release(s->target);
	neu_texture_release(s->shadow);
	neu_texture_release(s->color);
	neu_texture_release(s->depths);
	neu_texture_release(s->samples);
	for (i = 0; i < 2; i++)
		neu_texture_release(s->constants[i]);
	neu_fence_release(s->fence);
	neu_buffer_release(s->indices);
	neu_buffer_release(s->corners);
	neu_gpu_destroy(&s->gpu);
}

static void prepare(const struct scene *s, neu_cmd_t cmd)
{
	static const float depths[] = { 0.5F, 0.25F };
	neu_compute_t enc = neu_compute_begin_parallel(cmd);

	neu_compute_bytes(enc, 0, depths, sizeof(depths));
	neu_compute_buffer(enc, 1, s->corners, CORNERS);
	neu_compute_buffer(enc, 2, s->indices, 0);
	neu_gpu_run(&s->gpu, enc, NEU_KERNEL_fill, NEU_BUFFERS(), NEU_ARGS(), 6,
		    1, 1);
	neu_compute_signal(enc, s->fence);
	neu_compute_end(enc);
}

static neu_draw_t begin(const struct scene *s, neu_cmd_t cmd,
			neu_target_t target)
{
	static const float still[4];
	neu_draw_t draw = neu_draw_begin(cmd, target);

	neu_draw_wait(draw, s->fence);
	neu_vertex_buffer(draw, 0, s->corners, CORNERS);
	neu_vertex_bytes(draw, 1, still, sizeof(still));
	return draw;
}

static void set_color(neu_draw_t draw, float red, float green, float blue,
		      float alpha)
{
	const float color[] = { red, green, blue, alpha };

	neu_fragment_bytes(draw, 0, color, sizeof(color));
}

static void draw_color(const struct scene *s, neu_cmd_t cmd)
{
	static const float behind[] = { 0.0F, 0.0F, 0.5F, 0.0F };
	neu_draw_t draw = begin(s, cmd, s->target);

	neu_fragment_buffer(draw, 1, neu_gpu_buffer(&s->gpu, s->gain),
			    NEU_OFFSET_STEP);
	neu_fragment_textures(draw, 0, s->constants, 2);
	set_color(draw, 1.0F, 1.0F, 1.0F, 1.0F);
	neu_draw_pipeline(draw, s->lay);
	neu_draw_depth(draw, s->modes[NEU_DEPTH_WRITE]);
	neu_draw_triangles(draw, 0, 3);
	/* The one that was laid is painted, and the nearer one is not. */
	neu_draw_pipeline(draw, s->paint);
	neu_draw_depth(draw, s->modes[NEU_DEPTH_EQUAL]);
	neu_draw_triangles(draw, 3, 3);
	set_color(draw, 0.25F, 0.5F, 0.0F, 0.5F);
	neu_draw_triangles(draw, 0, 3);
	/* The nearer one over it: once on the left, twice on the right. */
	neu_draw_pipeline(draw, s->blend);
	neu_draw_depth(draw, s->modes[NEU_DEPTH_READ]);
	neu_draw_scissor(draw, 0, 0, EDGE / 2, EDGE);
	set_color(draw, 0.5F, 0.0F, 0.0F, 0.5F);
	neu_draw_indexed(draw, s->indices, 3, 3);
	neu_draw_scissor(draw, 0, 0, EDGE, EDGE);
	neu_draw_viewport(draw, (neu_viewport_t){ EDGE / 2, 0, EDGE / 2, EDGE,
						  0, 1 });
	set_color(draw, 0.0F, 0.0F, 0.25F, 0.0F);
	neu_draw_instances(draw, 3, 3, 2);
	/* Too far to be seen. */
	neu_vertex_bytes(draw, 1, behind, sizeof(behind));
	neu_draw_triangles(draw, 3, 3);
	neu_draw_end(draw);
}

static void draw_shadow(const struct scene *s, neu_cmd_t cmd)
{
	neu_draw_t draw = begin(s, cmd, s->shadow_target);

	neu_draw_pipeline(draw, s->lay_shadow);
	neu_draw_depth(draw, s->modes[NEU_DEPTH_WRITE]);
	/* The part of the depths that this fills starts at the middle. */
	neu_draw_viewport(draw,
			  (neu_viewport_t){ 0, 0, EDGE, EDGE / 2, 0.5, 1 });
	neu_draw_triangles(draw, 0, 6);
	neu_draw_end(draw);
}

NEU_TEST(a_frame_draws_what_a_kernel_prepared)
{
	static const float left[] = { 0.625F, 0.25F, 0.0F, 0.75F };
	static const float right[] = { 0.25F, 0.5F, 0.5F, 0.5F };
	neu_cmd_t first, last;
	struct neu_pass pass;
	struct scene s = {};
	struct neu_err err;
	float out[3][4];
	double span[2];
	u32 id, i;

	create_scene(&s);
	CHECK_OK(neu_gpu_alloc(&id, &s.gpu, sizeof(out), &err), &err);
	CHECK_OK(neu_gpu_command(&first, &s.gpu, &err), &err);
	prepare(&s, first);
	neu_cmd_commit(first);
	CHECK_OK(neu_gpu_command(&last, &s.gpu, &err), &err);
	CHECK(neu_cmd_queue(first) == neu_cmd_queue(last));
	draw_shadow(&s, last);
	draw_color(&s, last);
	neu_cmd_commit(last);
	CHECK_OK(neu_cmd_drain(span, first, &last, &err), &err);
	CHECK(!neu_cmd_failure(first));
	if (has_gpu_times(&s.gpu)) {
		CHECK_GT(span[0], 0.0);
		CHECK_GT(span[1], span[0]);
		CHECK_GT(neu_cmd_seconds(first), 0.0);
		CHECK_LE(neu_cmd_seconds(first), span[1] - span[0]);
	} else {
		CHECK_EQ(span[0], 0.0);
		CHECK_EQ(span[1], 0.0);
		CHECK_EQ(neu_cmd_seconds(first), 0.0);
	}
	CHECK_OK(neu_gpu_begin(&pass, &s.gpu, &err), &err);
	neu_compute_texture(pass.enc, 0, s.color);
	neu_compute_texture(pass.enc, 1, s.shadow);
	neu_gpu_run(&s.gpu, pass.enc, NEU_KERNEL_scale, NEU_BUFFERS(id),
		    NEU_ARGS(), 1, 1, 1);
	CHECK_OK(neu_gpu_finish(NULL, pass.cmd, pass.enc, &err), &err);
	CHECK_OK(neu_gpu_read(out, &s.gpu, id, sizeof(out), &err), &err);
	for (i = 0; i < 4; i++) {
		CHECK_NEAR(out[0][i], left[i], 1e-3F);
		CHECK_NEAR(out[1][i], right[i], 1e-3F);
	}
	/* The nearer triangle, in the half that the viewport left free. */
	CHECK_NEAR(out[2][0], 0.625F, 1e-6F);
	CHECK_EQ(out[2][1], 1.0F);
	destroy_scene(&s);
}

NEU_TEST(the_platforms_scaler_fills_the_output)
{
	const struct neu_extent input = { 640, 360 };
	/* A smaller part of the input than the scaler was made for. */
	const struct neu_extent content = { 480, 270 };
	struct neu_texture_desc desc = {
		.what = "Input",
		.format = NEU_FORMAT_RGBA16F,
		.levels = 1,
		.width = input.width,
		.height = input.height,
	};
	neu_texture_t from, to;
	struct neu_pass pass;
	neu_scaler_t scaler;
	struct neu_gpu gpu;
	struct neu_err err;
	float out[2][4];
	u8 use[2];
	u32 id;

	open_gpu(&gpu, neu_embedded_flat_metal(), both, ARRAY_SIZE(both));
	neu_scaler_create(&scaler, use, &gpu, input, false);
	if (!scaler) {
		CHECK_EQ(use[0], 0);
		CHECK_EQ(use[1], 0);
		neu_gpu_destroy(&gpu);
		return;
	}
	CHECK_OK(neu_gpu_alloc(&id, &gpu, sizeof(out), &err), &err);
	desc.use = use[0] | NEU_USE_WRITE;
	CHECK_OK(neu_texture_create(&from, &gpu, &desc, &err), &err);
	desc.use = use[1] | NEU_USE_SAMPLE;
	desc.width = NEU_OUTPUT_WIDTH;
	desc.height = NEU_OUTPUT_HEIGHT;
	CHECK_OK(neu_texture_create(&to, &gpu, &desc, &err), &err);
	CHECK_OK(neu_gpu_begin(&pass, &gpu, &err), &err);
	neu_compute_texture(pass.enc, 0, from);
	neu_gpu_run(&gpu, pass.enc, NEU_KERNEL_fill, NEU_BUFFERS(), NEU_ARGS(),
		    64, neu_extent_pixels(input) / 64, 1);
	neu_compute_end(pass.enc);
	neu_scaler_input(scaler, from, &content);
	neu_scaler_output(scaler, to);
	neu_scaler_encode(scaler, pass.cmd);
	pass.enc = neu_compute_begin(pass.cmd);
	neu_compute_texture(pass.enc, 0, to);
	neu_gpu_run(&gpu, pass.enc, NEU_KERNEL_scale, NEU_BUFFERS(id),
		    NEU_ARGS(), 1, 1, 1);
	CHECK_OK(neu_gpu_finish(NULL, pass.cmd, pass.enc, &err), &err);
	CHECK_OK(neu_gpu_read(out, &gpu, id, sizeof(out), &err), &err);
	CHECK_NEAR(out[0][1], 0.5F, 0.02F);
	CHECK_NEAR(out[1][1], 0.5F, 0.02F);
	neu_texture_release(to);
	neu_texture_release(from);
	neu_scaler_release(scaler);
	neu_gpu_destroy(&gpu);
}
