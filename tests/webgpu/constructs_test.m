/*
 * Each kernel of constructs.metal computes the same on Metal and on Dawn.
 *
 * The inputs come from the table: what a kernel reads is filled with a pattern,
 * and what it writes is compared, value by value.
 */
#include "dawn_lane.h"
#include "difference.h"
#include "metal_lane.h"
#include "neu/base/half.h"
#include "neu/base/mem.h"
#include "test.h"

enum {
	/* Enough for 256 threads that each write four structs. */
	BYTES = 1 << 16,
	THREADS = 256,
	SIDE = 16,
};

/* What the buffers that a kernel reads are filled with. */
enum fill {
	/* Any bits. */
	BITS,
	/* From -4 to 4 in steps of 1/16, which are exact in every type. */
	FLOATS,
	HALVES,
};

static const u8 constructs[] = {
#embed "constructs.metal"
};

static u32 next(u32 *state)
{
	*state ^= *state << 13;
	*state ^= *state >> 17;
	*state ^= *state << 5;
	return *state;
}

static float small_number(u32 *state)
{
	return (float)(s32)(next(state) % 128) / 16.0F - 4.0F;
}

static void fill_buffer(u8 *to, size_t size, enum fill fill, u32 seed)
{
	u32 state = seed;
	size_t at;
	u32 word;
	u16 half;
	float x;

	for (at = 0; at + 4 <= size; at += 4) {
		word = next(&state);
		x = small_number(&state);
		if (fill == FLOATS)
			memcpy(&word, &x, sizeof(word));
		if (fill == HALVES) {
			half = half_from_float(x);
			word = half | (u32)half_from_float(-x) << 16;
		}
		memcpy(to + at, &word, sizeof(word));
	}
}

/* struct Args of constructs.metal. */
static void fill_args(u8 *to, size_t size)
{
	static const s32 whole[4] = { 3, -5, 7, 1000 };
	static const u32 rest[4] = { 0x80000001, 1, 0, 64 };
	const float real[4] = { 0.5F, -1.25F, 3.0F, 100.0F };

	fill_buffer(to, size, FLOATS, 77);
	if (size < 48)
		return;
	memcpy(to, whole, sizeof(whole));
	memcpy(to + 16, real, sizeof(real));
	memcpy(to + 32, rest, sizeof(rest));
}

/* Textures of 16 x 16 with a pattern, by what the shader declares. */
static struct job_image image_of(const struct neu_wgsl_slot *slot)
{
	struct job_image image = {
		.shape = MTLTextureType2D,
		.format = job_format(MTLPixelFormatRGBA8Unorm),
		.usage = MTLTextureUsageShaderRead,
		.width = SIDE,
		.height = SIDE,
		.depth = 1,
		.layers = 1,
		.levels = 1,
	};

	if (slot->dimension == WGPUTextureViewDimension_2DArray) {
		image.shape = MTLTextureType2DArray;
		image.layers = 4;
	} else if (slot->dimension == WGPUTextureViewDimension_3D) {
		image.shape = MTLTextureType3D;
		image.width = image.height = image.depth = SIDE / 2;
	} else if (slot->dimension == WGPUTextureViewDimension_Cube) {
		image.shape = MTLTextureTypeCube;
		image.width = image.height = SIDE / 2;
		image.layers = 6;
		image.levels = 3;
	} else if (slot->sample == WGPUTextureSampleType_Depth) {
		image.format = job_format(MTLPixelFormatDepth32Float);
		image.usage |= MTLTextureUsageRenderTarget;
	} else if (slot->sample == WGPUTextureSampleType_Uint) {
		image.format = job_format(MTLPixelFormatR32Uint);
	} else if (slot->kind == NEU_WGSL_TEXTURE) {
		image.levels = 5;
	}
	if (slot->kind == NEU_WGSL_STORAGE_TEXTURE) {
		image.format = job_wgpu_format(slot->format);
		image.usage = MTLTextureUsageShaderWrite;
	}
	return image;
}

static void fill_image(struct job_image *image, u32 seed)
{
	u32 state = seed;
	float depth;
	size_t at;

	fill_buffer(image->data, image->size, BITS, seed);
	if (image->format->metal != MTLPixelFormatDepth32Float)
		return;
	for (at = 0; at < image->size; at += sizeof(depth)) {
		depth = (float)(next(&state) % 4096) / 4096.0F;
		memcpy(image->data + at, &depth, sizeof(depth));
	}
}

/* Give a stage all that its slots ask for. */
static void bind_all(struct job *job, struct job_binds *binds,
		     const struct neu_wgsl_entry *entry, enum fill fill)
{
	const struct neu_wgsl_slot *slot;
	struct job_image image;
	size_t size;
	s32 which;
	u32 i;

	for (i = 0; i < entry->nr_slots; i++) {
		slot = &entry->slots[i];
		if (slot->kind == NEU_WGSL_SAMPLER)
			continue;
		if (slot->group == NEU_WGSL_TEXTURES) {
			image = image_of(slot);
			/* Metal writes a cube as one, and WebGPU as layers. */
			if (!strcmp(entry->name, "writes_textures") &&
			    slot->metal == 3) {
				image.shape = MTLTextureTypeCube;
				image.width = image.height = SIDE / 2;
				image.layers = 6;
			}
			which = job_add_image(job, &image);
			if (slot->kind == NEU_WGSL_TEXTURE)
				fill_image(&job->images[which], 5 + i);
			binds->textures[slot->metal] = which;
			continue;
		}
		size = slot->kind == NEU_WGSL_UNIFORM ? slot->bytes : BYTES;
		which = job_add_memory(job, size);
		binds->buffers[slot->metal].memory = which;
		if (slot->kind == NEU_WGSL_UNIFORM)
			fill_args(job->memories[which].data, size);
		else if (slot->kind == NEU_WGSL_READ_STORAGE)
			fill_buffer(job->memories[which].data, size,
				    /* The second one holds indices. */
				    slot->metal == 3 ? BITS : fill, 99 + i);
	}
}

static mtl_library_t compile(mtl_device_t device)
{
	MTLCompileOptions *options =
		[[[MTLCompileOptions alloc] init] autorelease];
	NSString *text = [[[NSString alloc] initWithBytes:constructs
						   length:sizeof(constructs)
						 encoding:NSUTF8StringEncoding]
		autorelease];
	NSError *error = nil;
	mtl_library_t library;

	if (!device)
		neu_test_fail(__FILE__, __LINE__, "No Metal device available");
	options.languageVersion = MTLLanguageVersion3_1;
	library = [device newLibraryWithSource:text
				       options:options
					 error:&error];
	if (!library)
		neu_test_fail(__FILE__, __LINE__, "%s",
			      neu_objc_describe(error));
	return [library autorelease];
}

/* One result for all outputs: the worst of each number. */
static void compare(struct difference *worst, const struct job *job,
		    const struct neu_wgsl_entry *entry,
		    const struct job_result *metal,
		    const struct job_result *dawn)
{
	const size_t nr = job->nr_memories + job->nr_images;
	struct difference d;
	bool found;
	u32 i;

	*worst = (struct difference){};
	for (i = 0; i < nr; i++) {
		if (i < job->nr_memories)
			found = entry && difference_of_memory(&d, job, entry, i,
							      metal, dawn);
		else
			found = difference_of_image(&d, job,
						    i - (u32)job->nr_memories,
						    metal, dawn);
		if (!found)
			continue;
		worst->nr += d.nr;
		worst->other += d.other;
		worst->wrong += d.wrong;
		worst->max = max(worst->max, d.max);
	}
}

static void run(struct difference *d, const struct job *job, mtl_queue_t queue,
		const struct neu_wgsl_entry *entry)
{
	struct job_result metal = {}, dawn = {};
	struct metal_lane first;
	struct dawn_lane second;
	struct neu_err err;
	struct dawn device;

	job_result_init(&metal, job);
	job_result_init(&dawn, job);
	CHECK_OK(metal_lane_open(&first, job, queue, nil, &err), &err);
	CHECK_OK(metal_lane_run(NULL, &first, 1, &err), &err);
	CHECK_OK(metal_lane_read(&metal, &first, &err), &err);
	metal_lane_close(&first);
	CHECK_OK(dawn_open(&device, DAWN_CHECKED, &err), &err);
	CHECK_OK(dawn_lane_open(&second, job, &device, "constructs", &err),
		 &err);
	CHECK_OK(dawn_lane_run(NULL, &second, 1, &err), &err);
	CHECK_OK(dawn_lane_read(&dawn, &second, &err), &err);
	dawn_lane_close(&second);
	dawn_close(&device);
	compare(d, job, entry, &metal, &dawn);
	job_result_destroy(&metal);
	job_result_destroy(&dawn);
}

/*
 * Run a kernel on both. No number may be off by more than @tolerance, and with
 * a tolerance of 0 all bits are the same.
 */
static void check(const char *kernel, enum fill fill, double tolerance)
{
	const struct neu_wgsl_entry *entry =
		neu_wgsl_find("constructs", kernel);
	mtl_device_t device __free(objc) = MTLCreateSystemDefaultDevice();
	mtl_queue_t queue __free(objc) = [device newCommandQueue];
	struct job_program program = {};
	id<MTLFunction> function;
	struct difference d;
	NSError *error = nil;
	const u16 *group;
	struct job job;

	CHECK(entry != NULL);
	group = entry->workgroup;
	strlcpy(program.names[0], kernel, sizeof(program.names[0]));
	function =
		[[compile(device) newFunctionWithName:@(kernel)] autorelease];
	program.compute = [[device newComputePipelineStateWithFunction:function
								 error:&error]
		autorelease];
	if (!program.compute)
		neu_test_fail(__FILE__, __LINE__, "%s: %s", kernel,
			      neu_objc_describe(error));
	job_init(&job);
	job.kernel = &program;
	job.group = MTLSizeMake(group[0], group[1], group[2]);
	job.groups = MTLSizeMake(THREADS / group[0], 1, 1);
	if (group[1] > 1)
		job.groups = MTLSizeMake(SIDE / group[0], SIDE / group[1], 1);
	bind_all(&job, &job.binds, entry, fill);
	job_mark_written(&job, "constructs");
	run(&d, &job, queue, entry);
	job_destroy(&job);
	/* A kernel that wrote nothing would agree with everything. */
	CHECK_GE(d.nr, THREADS / 2);
	CHECK_EQ(d.wrong, 0);
	if (tolerance == 0.0)
		CHECK_EQ(d.other, 0);
	else
		CHECK_LE(d.max, tolerance);
}

/* Values in memory */

NEU_TEST(loads_scalars)
{
	check("loads_scalars", BITS, 0);
}

NEU_TEST(loads_packed_half3)
{
	check("loads_packed_half3", HALVES, 0);
}

NEU_TEST(loads_halves)
{
	check("loads_halves", HALVES, 0);
}

NEU_TEST(loads_packed_float3)
{
	check("loads_packed_float3", FLOATS, 0);
}

NEU_TEST(loads_small_vectors)
{
	check("loads_small_vectors", BITS, 0);
}

NEU_TEST(loads_struct)
{
	check("loads_struct", FLOATS, 1e-5);
}

NEU_TEST(loads_struct_of_small_values)
{
	check("loads_struct_of_small_values", FLOATS, 0);
}

NEU_TEST(loads_matrix)
{
	check("loads_matrix", FLOATS, 1e-4);
}

NEU_TEST(loads_uniform_struct)
{
	check("loads_uniform_struct", FLOATS, 0);
}

NEU_TEST(loads_uniform_values)
{
	check("loads_uniform_values", FLOATS, 1e-2);
}

NEU_TEST(loads_weights)
{
	check("loads_weights", FLOATS, 1e-2);
}

NEU_TEST(loads_large_table)
{
	check("loads_large_table", FLOATS, 0);
}

NEU_TEST(stores_halves)
{
	check("stores_halves", FLOATS, 0);
}

NEU_TEST(stores_struct)
{
	check("stores_struct", FLOATS, 0);
}

NEU_TEST(stores_bytes)
{
	check("stores_bytes", BITS, 0);
}

NEU_TEST(stores_small_values)
{
	check("stores_small_values", BITS, 0);
}

NEU_TEST(loads_what_was_widened)
{
	check("loads_what_was_widened", FLOATS, 0);
}

NEU_TEST(stores_pixels)
{
	check("stores_pixels", FLOATS, 0);
}

NEU_TEST(loads_pixels)
{
	check("loads_pixels", BITS, 0);
}

NEU_TEST(loads_a_named_pixel)
{
	check("loads_a_named_pixel", BITS, 0);
}

NEU_TEST(loads_pixels_as_bytes)
{
	check("loads_pixels_as_bytes", BITS, 0);
}

NEU_TEST(stores_elements)
{
	check("stores_elements", FLOATS, 0);
}

NEU_TEST(stores_ones_beside_fours)
{
	check("stores_ones_beside_fours", FLOATS, 0);
}

NEU_TEST(stores_parts_of_small_vectors)
{
	check("stores_parts_of_small_vectors", BITS, 0);
}

/* Values */

NEU_TEST(whole_numbers)
{
	check("whole_numbers", BITS, 0);
}

NEU_TEST(small_numbers_wrap)
{
	check("small_numbers_wrap", BITS, 0);
}

NEU_TEST(conversions)
{
	check("conversions", FLOATS, 1e-3);
}

NEU_TEST(reals_as_truth)
{
	check("reals_as_truth", FLOATS, 0);
}

NEU_TEST(clamps_reals)
{
	check("clamps_reals", BITS, 0);
}

NEU_TEST(small_vectors)
{
	check("small_vectors", BITS, 0);
}

NEU_TEST(bits_as_other_types)
{
	check("bits_as_other_types", BITS, 0);
}

NEU_TEST(constants)
{
	check("constants", FLOATS, 1e-4);
}

NEU_TEST(works_out_arguments_once)
{
	check("works_out_arguments_once", BITS, 0);
}

NEU_TEST(rounds_numbers)
{
	check("rounds_numbers", FLOATS, 0);
}

NEU_TEST(vectors)
{
	check("vectors", FLOATS, 1e-5);
}

NEU_TEST(matrices)
{
	check("matrices", FLOATS, 1e-4);
}

NEU_TEST(math_functions)
{
	check("math_functions", FLOATS, 1e-2);
}

NEU_TEST(rounds_near_halves)
{
	check("rounds_near_halves", BITS, 0);
}

NEU_TEST(rounding)
{
	check("rounding", FLOATS, 0);
}

NEU_TEST(bit_functions)
{
	check("bit_functions", BITS, 0);
}

NEU_TEST(unpacks_norms)
{
	check("unpacks_norms", BITS, 1e-5);
}

/* Order and control flow */

NEU_TEST(side_effects)
{
	check("side_effects", BITS, 0);
}

NEU_TEST(uses_what_a_test_wrote)
{
	check("uses_what_a_test_wrote", BITS, 0);
}

NEU_TEST(works_in_order)
{
	check("works_in_order", BITS, 0);
}

NEU_TEST(keeps_places)
{
	check("keeps_places", FLOATS, 0);
}

NEU_TEST(picks_only_one_side)
{
	check("picks_only_one_side", FLOATS, 1e-5);
}

NEU_TEST(loops)
{
	check("loops", BITS, 0);
}

NEU_TEST(unrolled_loop)
{
	check("unrolled_loop", FLOATS, 1e-4);
}

NEU_TEST(heavy_loops)
{
	check("heavy_loops", FLOATS, 1e-3);
}

NEU_TEST(switches)
{
	check("switches", BITS, 0);
}

NEU_TEST(early_returns)
{
	check("early_returns", FLOATS, 0);
}

NEU_TEST(picked_axis)
{
	check("picked_axis", FLOATS, 1e-5);
}

NEU_TEST(names_and_scopes)
{
	check("names_and_scopes", FLOATS, 0);
}

NEU_TEST(names_that_come_again)
{
	check("names_that_come_again", BITS, 0);
}

/* Functions and groups of threads */

NEU_TEST(functions)
{
	check("functions", FLOATS, 1e-4);
}

NEU_TEST(struct_of_pointers)
{
	check("struct_of_pointers", FLOATS, 0);
}

NEU_TEST(moving_pointers)
{
	check("moving_pointers", HALVES, 1e-4);
}

NEU_TEST(shares_in_groups)
{
	check("shares_in_groups", BITS, 0);
}

NEU_TEST(threads_in_a_plane)
{
	check("threads_in_a_plane", BITS, 0);
}

/* Textures. The filter of a GPU counts in steps of 1/256. */

NEU_TEST(reads_textures)
{
	check("reads_textures", BITS, 1e-2);
}

NEU_TEST(samples_textures)
{
	check("samples_textures", BITS, 1e-2);
}

NEU_TEST(samples_in_order)
{
	check("samples_in_order", BITS, 1e-2);
}

NEU_TEST(samples_with_gradients)
{
	check("samples_with_gradients", BITS, 1e-2);
}

NEU_TEST(clamps_to_zero)
{
	check("clamps_to_zero", BITS, 1e-2);
}

NEU_TEST(compares_depth)
{
	check("compares_depth", BITS, 1e-2);
}

NEU_TEST(sizes_of_textures)
{
	check("sizes_of_textures", BITS, 0);
}

NEU_TEST(writes_textures)
{
	check("writes_textures", BITS, 1e-3);
}

/* The two stages of a draw */

/* A target of the pass: @side texels a side. */
static s32 add_target(struct job *job, MTLPixelFormat format, u32 side)
{
	const struct job_image image = {
		.shape = MTLTextureType2D,
		.format = job_format(format),
		.usage = MTLTextureUsageRenderTarget,
		.width = side,
		.height = side,
		.depth = 1,
		.layers = 1,
		.levels = 1,
	};

	return job_add_image(job, &image);
}

static mtl_render_pipeline_t build(MTLRenderPipelineDescriptor *desc,
				   mtl_device_t device, bool colored)
{
	const mtl_library_t library = compile(device);
	mtl_render_pipeline_t pipeline;
	NSError *error = nil;

	desc.vertexFunction =
		[[library newFunctionWithName:@"corner"] autorelease];
	desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
	if (colored) {
		desc.fragmentFunction =
			[[library newFunctionWithName:@"pixel"] autorelease];
		desc.colorAttachments[0].pixelFormat =
			MTLPixelFormatRGBA16Float;
		desc.rasterSampleCount = 4;
	}
	pipeline = [device newRenderPipelineStateWithDescriptor:desc
							  error:&error];
	if (!pipeline)
		neu_test_fail(__FILE__, __LINE__, "%s",
			      neu_objc_describe(error));
	return [pipeline autorelease];
}

static mtl_depth_state_t less_equal(mtl_device_t device)
{
	MTLDepthStencilDescriptor *desc =
		[[[MTLDepthStencilDescriptor alloc] init] autorelease];

	desc.depthCompareFunction = MTLCompareFunctionLessEqual;
	desc.depthWriteEnabled = YES;
	return [[device newDepthStencilStateWithDescriptor:desc] autorelease];
}

/* Draw three triangles that cross, in color or as depth alone. */
static void check_draw(bool colored, double tolerance)
{
	enum { TARGET = 64 };
	mtl_device_t device __free(objc) = MTLCreateSystemDefaultDevice();
	mtl_queue_t queue __free(objc) = [device newCommandQueue];
	MTLRenderPipelineDescriptor *desc =
		[[[MTLRenderPipelineDescriptor alloc] init] autorelease];
	struct job_program program = {
		.names = { "corner" },
		.render = build(desc, device, colored),
		.descriptor = desc,
	};
	struct difference d;
	struct job_draw *draw;
	struct job job;

	if (colored)
		strlcpy(program.names[1], "pixel", sizeof(program.names[1]));
	job_init(&job);
	job.target.width = TARGET;
	job.target.height = TARGET;
	job.target.samples = colored ? 4 : 1;
	job.target.has_depth = true;
	job.target.depth_format = MTLPixelFormatDepth32Float;
	job.target.clear = MTLClearColorMake(0.25, 0.5, 0.75, 1.0);
	job.target.clear_depth = 1.0;
	if (colored)
		job.target.color =
			add_target(&job, MTLPixelFormatRGBA16Float, TARGET);
	else
		job.target.depth =
			add_target(&job, MTLPixelFormatDepth32Float, TARGET);
	draw = job_add_draw(&job, &program);
	draw->viewport =
		(MTLViewport){ 4.0, 4.0, TARGET - 8.0, TARGET - 8.0, 0.0, 0.9 };
	draw->compare = MTLCompareFunctionLessEqual;
	draw->depth_write = true;
	draw->depth_state = less_equal(device);
	draw->count = 3;
	draw->instances = 3;
	bind_all(&job, &draw->binds[0], neu_wgsl_find("constructs", "corner"),
		 FLOATS);
	if (colored)
		bind_all(&job, &draw->binds[1],
			 neu_wgsl_find("constructs", "pixel"), FLOATS);
	job_mark_written(&job, "constructs");
	run(&d, &job, queue, NULL);
	job_destroy(&job);
	CHECK_GE(d.nr, TARGET * TARGET / 4);
	CHECK_EQ(d.wrong, 0);
	CHECK_LE(d.max, tolerance);
}

NEU_TEST(draws_triangles)
{
	check_draw(true, 1e-2);
}

NEU_TEST(draws_depth)
{
	check_draw(false, 1e-6);
}
