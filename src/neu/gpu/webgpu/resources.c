/* What a session loads, as Dawn wants it: buffers, textures, pipelines. */
#include "neu/gpu/webgpu/device.h"

#include "neu/base/file.h"

struct neu_webgpu_fence {
	/* Dawn orders the passes, so a fence holds nothing. */
	u8 nothing;
};

/* Buffers */

WGPUBuffer neu_webgpu_buffer(const struct neu_webgpu_device *device,
			     size_t size, WGPUBufferUsage usage)
{
	return wgpuDeviceCreateBuffer(device->device,
				      &(WGPUBufferDescriptor){ .usage = usage,
							       .size = size });
}

/*
 * What the C code calls a buffer may be bound in every way. It gets room for
 * one more element than fits: a shader reads the last one as a whole, and one
 * that is cut off would not be there.
 */
static WGPUBuffer make_buffer(const struct neu_webgpu_device *device, size_t n,
			      bool mapped)
{
	enum { ELEMENT = 64 };

	return wgpuDeviceCreateBuffer(
		device->device,
		&(WGPUBufferDescriptor){ .usage = WGPUBufferUsage_Storage |
						  WGPUBufferUsage_Uniform |
						  WGPUBufferUsage_Index |
						  WGPUBufferUsage_CopySrc |
						  WGPUBufferUsage_CopyDst,
					 .size = roundup_to(n, 16) + ELEMENT,
					 .mappedAtCreation = mapped });
}

int neu_buffer_create(neu_buffer_t *out, const struct neu_gpu *gpu, size_t n,
		      struct neu_err *err)
{
	struct neu_webgpu_device *device = gpu->session->device;
	char what[64];
	int ret;

	*out = make_buffer(device, n, false);
	snprintf(what, sizeof(what), "WebGPU allocation of %zu bytes", n);
	ret = neu_webgpu_made(device, what, err);
	if (ret) {
		neu_buffer_release(*out);
		*out = NULL;
	}
	return ret;
}

static u32 add_slot(struct neu_gpu *gpu, neu_buffer_t buffer, size_t n)
{
	const size_t slot = gpu->nr_slots;

	gpu->slots = neu_grow(gpu->slots, &gpu->cap_slots, slot + 1,
			      sizeof(*gpu->slots));
	gpu->slots[slot] = (struct neu_gpu_slot){ .buffer = buffer, .len = n };
	gpu->nr_slots = slot + 1;
	return (u32)slot;
}

int neu_gpu_alloc(u32 *id, struct neu_gpu *gpu, size_t n, struct neu_err *err)
{
	neu_buffer_t buffer;
	int ret;

	ret = neu_buffer_create(&buffer, gpu, n, err);
	if (!ret)
		*id = add_slot(gpu, buffer, n);
	return ret;
}

int neu_gpu_pool(u32 *ids, size_t count, struct neu_gpu *gpu, size_t n,
		 struct neu_err *err)
{
	size_t i;
	int ret;

	for (i = 0; i < count; i++) {
		ret = neu_gpu_alloc(&ids[i], gpu, n, err);
		if (ret)
			return ret;
	}
	return 0;
}

/* Add a buffer holding the next @n bytes of @file. */
static int gpu_read(u32 *id, struct neu_gpu *gpu, FILE *file, size_t n,
		    struct neu_err *err)
{
	struct neu_webgpu_device *device = gpu->session->device;
	const neu_buffer_t buffer = make_buffer(device, n, true);
	void *to;
	int ret;

	ret = neu_webgpu_made(device, "WebGPU allocation", err);
	if (!ret) {
		to = wgpuBufferGetMappedRange(buffer, 0, WGPU_WHOLE_MAP_SIZE);
		ret = to ? neu_read_exact(file, to, n, err) :
			   neu_fail(err, -EIO, "Dawn mapped nothing");
	}
	if (ret) {
		neu_buffer_release(buffer);
		return ret;
	}
	wgpuBufferUnmap(buffer);
	*id = add_slot(gpu, buffer, n);
	return 0;
}

int neu_gpu_load(u32 *id, struct neu_gpu *gpu, const char *path, size_t n,
		 struct neu_err *err)
{
	FILE *file;
	u64 len;
	int ret;

	ret = neu_open_file(&file, path, err);
	if (ret)
		return ret;
	ret = neu_stream_len(&len, file, err);
	if (!ret && len != n)
		ret = neu_fail(err, -EBADMSG, "Expected %zu bytes in %s", n,
			       path);
	if (!ret)
		ret = gpu_read(id, gpu, file, n, err);
	fclose(file);
	return ret;
}

void neu_gpu_drop(struct neu_gpu *gpu, size_t mark)
{
	while (gpu->nr_slots > mark)
		neu_buffer_release(gpu->slots[--gpu->nr_slots].buffer);
}

/* Dawn does it between what was committed before and what comes after. */
void neu_gpu_write(const struct neu_gpu *gpu, u32 id, const void *data,
		   size_t len)
{
	CLASS(neu_webgpu_pool, pool)();
	const WGPUQueue queue = gpu->session->device->queue;
	const neu_buffer_t buffer = neu_gpu_buffer(gpu, id);
	const size_t whole = len / 4 * 4;
	u32 last = 0;

	BUG_ON(len > neu_gpu_len(gpu, id) ||
	       (len != whole && len != neu_gpu_len(gpu, id)));
	if (whole)
		wgpuQueueWriteBuffer(queue, buffer, 0, data, whole);
	if (len == whole)
		return;
	memcpy(&last, (const u8 *)data + whole, len - whole);
	wgpuQueueWriteBuffer(queue, buffer, whole, &last, sizeof(last));
}

/* Textures */

/* clang-format off */
#define ASTC(w, h)                                                    \
	[NEU_FORMAT_ASTC_##w##X##h] =                                 \
		{ WGPUTextureFormat_ASTC##w##x##h##Unorm, w, h, 16 }, \
	[NEU_FORMAT_ASTC_##w##X##h##_SRGB] =                          \
		{ WGPUTextureFormat_ASTC##w##x##h##UnormSrgb, w, h, 16 }
/* clang-format on */

static const struct {
	WGPUTextureFormat texel;
	/* Texels of a block across and down, and its bytes. */
	u8 width;
	u8 height;
	u8 bytes;
} formats[NEU_FORMATS] = {
	[NEU_FORMAT_RGBA8] = { WGPUTextureFormat_RGBA8Unorm, 1, 1, 4 },
	[NEU_FORMAT_RGBA8_SRGB] = { WGPUTextureFormat_RGBA8UnormSrgb, 1, 1, 4 },
	[NEU_FORMAT_RG8] = { WGPUTextureFormat_RG8Unorm, 1, 1, 2 },
	[NEU_FORMAT_R16F] = { WGPUTextureFormat_R16Float, 1, 1, 2 },
	[NEU_FORMAT_RGBA16F] = { WGPUTextureFormat_RGBA16Float, 1, 1, 8 },
	[NEU_FORMAT_DEPTH32F] = { WGPUTextureFormat_Depth32Float, 1, 1, 4 },
	ASTC(4, 4),
	ASTC(5, 4),
	ASTC(5, 5),
	ASTC(6, 5),
	ASTC(6, 6),
	ASTC(8, 5),
	ASTC(8, 6),
	ASTC(8, 8),
	ASTC(10, 5),
	ASTC(10, 6),
	ASTC(10, 8),
	ASTC(10, 10),
	ASTC(12, 10),
	ASTC(12, 12),
};

/* Whether neu_blit_mips() may follow. The layers of a 3D texture have none. */
static bool gets_mips(const struct neu_texture_desc *desc, u32 levels)
{
	return levels > 1 && desc->format < NEU_FORMAT_ASTC_4X4 &&
	       desc->shape != NEU_SHAPE_3D;
}

/* Kernels write fewer formats than on Metal, and then a wider one does. */
static WGPUTextureFormat native_format(const struct neu_texture_desc *desc,
				       bool mips)
{
	if (desc->use & NEU_USE_WRITE) {
		if (desc->format == NEU_FORMAT_R16F)
			return WGPUTextureFormat_RGBA16Float;
		if (desc->format == NEU_FORMAT_RG8)
			return WGPUTextureFormat_RGBA8Unorm;
	}
	/* A kernel makes the levels, and it writes no sRGB. */
	if (mips && desc->format == NEU_FORMAT_RGBA8_SRGB)
		return WGPUTextureFormat_RGBA8Unorm;
	return formats[desc->format].texel;
}

static WGPUTextureUsage native_usage(const struct neu_webgpu_device *device,
				     const struct neu_texture_desc *desc,
				     bool mips)
{
	WGPUTextureUsage usage = 0;

	if (desc->samples > 1 && !(desc->use & NEU_USE_SAMPLE))
		return WGPUTextureUsage_RenderAttachment |
		       (device->has_tiles ?
				WGPUTextureUsage_TransientAttachment :
				0);
	if (desc->use & NEU_USE_SAMPLE || mips)
		usage |= WGPUTextureUsage_TextureBinding;
	if (desc->use & NEU_USE_WRITE || mips)
		usage |= WGPUTextureUsage_StorageBinding;
	if (desc->use & NEU_USE_TARGET)
		usage |= WGPUTextureUsage_RenderAttachment;
	if (desc->format != NEU_FORMAT_DEPTH32F)
		usage |= WGPUTextureUsage_CopyDst;
	return usage;
}

/* The levels down to one texel. The layers of an array never get fewer. */
static u32 whole_chain(const struct neu_texture_desc *desc)
{
	u32 edge = max(desc->width, desc->height);
	u32 levels = 1;

	if (desc->shape == NEU_SHAPE_3D)
		edge = max(edge, desc->depth);
	while (edge >>= 1)
		levels++;
	return levels;
}

/* A view of @levels levels from the largest, with all layers. */
static WGPUTextureView make_view(WGPUTexture texture, WGPUTextureFormat format,
				 WGPUTextureViewDimension dimension, u32 levels)
{
	const WGPUTextureViewDescriptor desc = {
		.format = format,
		.dimension = dimension,
		.mipLevelCount = levels,
		.arrayLayerCount = WGPU_ARRAY_LAYER_COUNT_UNDEFINED,
		/* No kernel can write sRGB, so such a view must not say so. */
		.usage = format == WGPUTextureFormat_RGBA8UnormSrgb ?
				 WGPUTextureUsage_TextureBinding :
				 WGPUTextureUsage_None,
	};

	return wgpuTextureCreateView(texture, &desc);
}

/* A shader reads a cube as such, and a kernel writes its sides as layers. */
static void make_views(struct neu_webgpu_texture *t, enum neu_shape shape,
		       WGPUTextureFormat format)
{
	static const WGPUTextureViewDimension dimensions[] = {
		[NEU_SHAPE_2D] = WGPUTextureViewDimension_2D,
		[NEU_SHAPE_ARRAY] = WGPUTextureViewDimension_2DArray,
		[NEU_SHAPE_3D] = WGPUTextureViewDimension_3D,
		[NEU_SHAPE_CUBE] = WGPUTextureViewDimension_Cube,
	};
	const WGPUTextureViewDimension across =
		shape == NEU_SHAPE_CUBE ? WGPUTextureViewDimension_2DArray :
					  dimensions[shape];

	t->dimension = dimensions[shape];
	t->view = make_view(t->texture, format, t->dimension, t->levels);
	t->written =
		make_view(t->texture, WGPUTextureFormat_Undefined, across, 1);
}

static struct neu_webgpu_texture *
make_texture(const struct neu_webgpu_device *device,
	     const struct neu_texture_desc *desc)
{
	const u32 levels = desc->levels ? desc->levels : whole_chain(desc);
	const bool mips = gets_mips(desc, levels);
	const WGPUTextureFormat format = native_format(desc, mips);
	const WGPUTextureFormat srgb = WGPUTextureFormat_RGBA8UnormSrgb;
	const bool decoded = desc->format == NEU_FORMAT_RGBA8_SRGB &&
			     format != srgb;
	struct neu_webgpu_texture *t = neu_zalloc(sizeof(*t));

	t->refs = 1;
	t->width = desc->width;
	t->height = desc->height;
	t->depth = desc->shape == NEU_SHAPE_CUBE ? 6 :
		   desc->shape == NEU_SHAPE_2D	 ? 1 :
						   desc->depth;
	t->levels = levels;
	t->srgb = decoded;
	t->texture = wgpuDeviceCreateTexture(
		device->device,
		&(WGPUTextureDescriptor){
			.label = neu_webgpu_text(desc->what),
			.usage = native_usage(device, desc, mips),
			.dimension = desc->shape == NEU_SHAPE_3D ?
					     WGPUTextureDimension_3D :
					     WGPUTextureDimension_2D,
			.size = { t->width, t->height, t->depth },
			.format = format,
			.mipLevelCount = levels,
			.sampleCount = max_t(u32, desc->samples, 1),
			.viewFormatCount = decoded ||
					   desc->use & NEU_USE_SRGB_VIEW,
			.viewFormats = &srgb });
	make_views(t, desc->shape, decoded ? srgb : format);
	return t;
}

int neu_texture_create(neu_texture_t *out, const struct neu_gpu *gpu,
		       const struct neu_texture_desc *desc, struct neu_err *err)
{
	struct neu_webgpu_device *device = gpu->session->device;
	int ret;

	*out = make_texture(device, desc);
	ret = neu_webgpu_made(device, desc->what, err);
	if (ret) {
		neu_texture_release(*out);
		*out = NULL;
	}
	return ret;
}

int neu_texture_srgb(neu_texture_t *out, neu_texture_t texture,
		     struct neu_err *err)
{
	struct neu_webgpu_texture *t = neu_alloc(sizeof(*t));

	/* A format that it was not made for is an error of Dawn's, later. */
	(void)err;
	*t = *texture;
	texture->refs++;
	t->base = texture;
	t->refs = 1;
	t->mips = NULL;
	t->view = make_view(t->texture, WGPUTextureFormat_RGBA8UnormSrgb,
			    t->dimension, t->levels);
	t->written = NULL;
	*out = t;
	return 0;
}

void neu_webgpu_drop_texture(neu_texture_t texture)
{
	u32 i;

	if (!texture || --texture->refs)
		return;
	for (i = 1; texture->mips && i < texture->levels; i++)
		wgpuBindGroupRelease(texture->mips[i]);
	free(texture->mips);
	wgpuTextureViewRelease(texture->view);
	if (texture->base) {
		neu_webgpu_drop_texture(texture->base);
	} else {
		wgpuTextureViewRelease(texture->written);
		wgpuTextureDestroy(texture->texture);
		wgpuTextureRelease(texture->texture);
	}
	free(texture);
}

int neu_texture_fill(neu_texture_t texture, const struct neu_gpu *gpu,
		     neu_blit_t blit, const struct neu_texture_desc *desc,
		     u32 levels, struct neu_bytes data, struct neu_err *err)
{
	CLASS(neu_webgpu_pool, pool)();
	struct neu_webgpu_device *device = gpu->session->device;
	const u32 layers = desc->shape == NEU_SHAPE_ARRAY ? desc->depth : 1;
	const u32 across = formats[desc->format].width;
	const u32 down = formats[desc->format].height;
	const u32 bytes = formats[desc->format].bytes;
	size_t at = 0;
	size_t size;
	u32 level, columns, rows;

	/* Dawn copies the texels at once, before all that is not committed. */
	(void)blit;
	/* A wider format than the data has is only for what kernels write. */
	BUG_ON(native_format(desc, false) != formats[desc->format].texel);
	for (level = 0; level < levels; level++) {
		columns = DIV_ROUND_UP(max(desc->width >> level, 1U), across);
		rows = DIV_ROUND_UP(max(desc->height >> level, 1U), down);
		size = (size_t)columns * rows * layers * bytes;
		BUG_ON(at + size > data.len);
		wgpuQueueWriteTexture(
			device->queue,
			&(WGPUTexelCopyTextureInfo){ .texture =
							     texture->texture,
						     .mipLevel = level },
			data.data + at, size,
			&(WGPUTexelCopyBufferLayout){ .bytesPerRow =
							      columns * bytes,
						      .rowsPerImage = rows },
			/* The small levels of blocks count as whole blocks. */
			&(WGPUExtent3D){ columns * across, rows * down,
					 layers });
		at += size;
	}
	BUG_ON(at != data.len);
	return neu_webgpu_made(device, desc->what, err);
}

neu_texture_t neu_webgpu_blank(struct neu_webgpu_device *device,
			       const struct neu_wgsl_slot *slot)
{
	const bool written = slot->kind == NEU_WGSL_STORAGE_TEXTURE;
	const WGPUTextureFormat format =
		written ? slot->format :
		slot->sample == WGPUTextureSampleType_Depth ?
			  WGPUTextureFormat_Depth32Float :
			  WGPUTextureFormat_RGBA8Unorm;
	struct neu_webgpu_blank *blank;
	struct neu_texture_desc desc = {
		.what = "Blank",
		.use = written ? NEU_USE_WRITE : NEU_USE_SAMPLE,
		.levels = 1,
		.width = 1,
		.height = 1,
		.depth = 1,
	};
	u32 i;

	for (i = 0; i < device->nr_blanks; i++) {
		blank = &device->blanks[i];
		if (blank->dimension == slot->dimension &&
		    blank->format == format && blank->written == written)
			return blank->texture;
	}
	BUG_ON(device->nr_blanks == NEU_WEBGPU_BLANKS);
	desc.format =
		format == WGPUTextureFormat_Depth32Float ? NEU_FORMAT_DEPTH32F :
		format == WGPUTextureFormat_RGBA16Float	 ? NEU_FORMAT_RGBA16F :
							   NEU_FORMAT_RGBA8;
	if (slot->dimension == WGPUTextureViewDimension_2DArray)
		desc.shape = NEU_SHAPE_ARRAY;
	else if (slot->dimension == WGPUTextureViewDimension_3D)
		desc.shape = NEU_SHAPE_3D;
	else if (slot->dimension == WGPUTextureViewDimension_Cube)
		desc.shape = NEU_SHAPE_CUBE;
	blank = &device->blanks[device->nr_blanks++];
	*blank = (struct neu_webgpu_blank){
		.dimension = slot->dimension,
		.format = format,
		.written = written,
		.texture = make_texture(device, &desc),
	};
	return blank->texture;
}

/* Pipelines and passes */

int neu_depth_create(neu_depth_t *out, const struct neu_gpu *gpu,
		     enum neu_depth_mode mode, struct neu_err *err)
{
	static const struct neu_webgpu_depth modes[NEU_DEPTH_MODES] = {
		{ NEU_DEPTH_WRITE },
		{ NEU_DEPTH_READ },
		{ NEU_DEPTH_EQUAL },
	};

	(void)gpu;
	(void)err;
	*out = &modes[mode];
	return 0;
}

WGPUShaderModule neu_webgpu_module(const struct neu_webgpu_device *device,
				   const char *name, struct neu_bytes text)
{
	const WGPUShaderSourceWGSL source = {
		.chain.sType = WGPUSType_ShaderSourceWGSL,
		.code = { .data = (const char *)text.data, .length = text.len },
	};

	return wgpuDeviceCreateShaderModule(
		device->device,
		&(WGPUShaderModuleDescriptor){
			.nextInChain = (WGPUChainedStruct *)&source,
			.label = neu_webgpu_text(name) });
}

static void on_pipeline(WGPUCreatePipelineAsyncStatus status,
			WGPURenderPipeline pipeline, WGPUStringView text,
			void *data, void *render)
{
	struct neu_webgpu_program *program = data;

	if (status == WGPUCreatePipelineAsyncStatus_Success)
		*(WGPURenderPipeline *)render = pipeline;
	else
		neu_webgpu_report(program->session->device, program->name,
				  text);
}

/* Let Dawn build the pipeline for one depth test on one of its threads. */
static WGPUFuture start_pipeline(struct neu_webgpu_program *program,
				 const struct neu_pipeline_desc *desc,
				 enum neu_depth_mode mode,
				 const WGPUShaderModule modules[2])
{
	static const WGPUBlendComponent over = {
		.operation = WGPUBlendOperation_Add,
		.srcFactor = WGPUBlendFactor_One,
		.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha,
	};
	static const WGPUBlendState blend = { .color = over, .alpha = over };
	const WGPUColorTargetState color = {
		.format = WGPUTextureFormat_RGBA16Float,
		.blend = desc->blend == NEU_BLEND_OVER ? &blend : NULL,
		.writeMask = desc->blend == NEU_BLEND_NO_COLOR ?
				     WGPUColorWriteMask_None :
				     WGPUColorWriteMask_All,
	};
	const WGPUFragmentState fragment = {
		.module = modules[1],
		.entryPoint = neu_webgpu_text(desc->fragment),
		.targetCount = 1,
		.targets = &color,
	};
	const WGPUDepthStencilState depth = {
		.format = WGPUTextureFormat_Depth32Float,
		.depthWriteEnabled = mode == NEU_DEPTH_WRITE ?
					     WGPUOptionalBool_True :
					     WGPUOptionalBool_False,
		.depthCompare = mode == NEU_DEPTH_EQUAL ?
					WGPUCompareFunction_Equal :
					WGPUCompareFunction_Less,
	};
	const WGPURenderPipelineDescriptor pipeline = {
		.label = neu_webgpu_text(program->name),
		.layout = program->layout,
		.vertex = { .module = modules[0],
			    .entryPoint = neu_webgpu_text(desc->vertex) },
		.primitive.topology = WGPUPrimitiveTopology_TriangleList,
		.depthStencil = &depth,
		.multisample = { .count = max_t(u32, desc->samples, 1),
				 .mask = UINT32_MAX },
		.fragment = desc->fragment ? &fragment : NULL,
	};

	return wgpuDeviceCreateRenderPipelineAsync(
		program->session->device->device, &pipeline,
		(WGPUCreateRenderPipelineAsyncCallbackInfo){
			.mode = WGPUCallbackMode_AllowProcessEvents,
			.callback = on_pipeline,
			.userdata1 = program,
			.userdata2 = &program->render[mode] });
}

/*
 * It returns before they are built, so that Dawn builds all of a session at
 * once. The next command list waits for them, and has their errors.
 */
int neu_pipeline_create(neu_pipeline_t *out, const struct neu_gpu *gpu,
			const struct neu_pipeline_desc *desc,
			struct neu_err *err)
{
	struct neu_webgpu_session *session = gpu->session;
	const struct neu_wgsl_entry *vertex =
		neu_wgsl_entry(session->text, desc->vertex);
	const struct neu_wgsl_entry *fragment =
		desc->fragment ? neu_wgsl_entry(session->text, desc->fragment) :
				 NULL;
	struct neu_webgpu_program *program;
	WGPUShaderModule modules[2] = {};
	u32 mode;

	*out = NULL;
	if (!vertex)
		return neu_fail(err, -EIO, "Missing %s shader", desc->vertex);
	if (desc->fragment && !fragment)
		return neu_fail(err, -EIO, "Missing %s shader", desc->fragment);
	program = neu_webgpu_program(session, vertex, fragment);
	modules[0] =
		neu_webgpu_module(session->device, desc->vertex, vertex->text);
	if (fragment)
		modules[1] = neu_webgpu_module(session->device, desc->fragment,
					       fragment->text);
	for (mode = 0; mode < NEU_DEPTH_MODES; mode++)
		if (desc->depths & BIT(mode))
			program->building[program->nr_building++] =
				start_pipeline(program, desc,
					       (enum neu_depth_mode)mode,
					       modules);
	wgpuShaderModuleRelease(modules[0]);
	if (modules[1])
		wgpuShaderModuleRelease(modules[1]);
	BUG_ON(!program->nr_building);
	session->building = neu_grow(session->building, &session->cap_building,
				     session->nr_building + 1,
				     sizeof(*session->building));
	session->building[session->nr_building++] = program;
	*out = program;
	return 0;
}

void neu_webgpu_settle(struct neu_webgpu_session *session)
{
	struct neu_webgpu_program *program;

	while (session->nr_building) {
		program = session->building[--session->nr_building];
		while (program->nr_building)
			neu_webgpu_wait(
				session->device,
				program->building[--program->nr_building]);
	}
}

void neu_webgpu_drop_program(struct neu_webgpu_program *program)
{
	u32 i;

	if (!program)
		return;
	/* Dawn still writes into one that it is building. */
	if (program->nr_building)
		neu_webgpu_settle(program->session);
	if (program->compute)
		wgpuComputePipelineRelease(program->compute);
	for (i = 0; i < NEU_DEPTH_MODES; i++)
		if (program->render[i])
			wgpuRenderPipelineRelease(program->render[i]);
	wgpuPipelineLayoutRelease(program->layout);
	for (i = 0; i < NEU_WGSL_GROUPS; i++)
		wgpuBindGroupLayoutRelease(program->groups[i]);
	free(program->slots);
	free(program);
}

int neu_target_create(neu_target_t *out, const struct neu_gpu *gpu,
		      const struct neu_target_desc *desc, struct neu_err *err)
{
	struct neu_webgpu_target *target = neu_zalloc(sizeof(*target));
	const neu_texture_t kept[] = { desc->color, desc->resolve,
				       desc->depth };
	u32 i;

	(void)gpu;
	(void)err;
	BUG_ON(!desc->depth);
	for (i = 0; i < ARRAY_SIZE(kept); i++) {
		target->kept[i] = kept[i];
		if (kept[i])
			kept[i]->refs++;
	}
	target->has_color = desc->color;
	target->color = (WGPURenderPassColorAttachment){
		.view = desc->color ? desc->color->written : NULL,
		.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
		.resolveTarget = desc->resolve ? desc->resolve->written : NULL,
		.loadOp = WGPULoadOp_Clear,
		.storeOp = desc->resolve ? WGPUStoreOp_Discard :
					   WGPUStoreOp_Store,
	};
	target->depth = (WGPURenderPassDepthStencilAttachment){
		.view = desc->depth->written,
		.depthLoadOp = WGPULoadOp_Clear,
		.depthStoreOp = desc->keep_depth ? WGPUStoreOp_Store :
						   WGPUStoreOp_Discard,
		.depthClearValue = 1.0F,
	};
	*out = target;
	return 0;
}

void neu_webgpu_drop_target(neu_target_t target)
{
	u32 i;

	if (!target)
		return;
	for (i = 0; i < ARRAY_SIZE(target->kept); i++)
		neu_webgpu_drop_texture(target->kept[i]);
	free(target);
}

int neu_fence_create(neu_fence_t *out, const struct neu_gpu *gpu,
		     struct neu_err *err)
{
	static const struct neu_webgpu_fence fence;

	(void)gpu;
	(void)err;
	*out = &fence;
	return 0;
}

void neu_scaler_create(neu_scaler_t *out, u8 use[2], const struct neu_gpu *gpu,
		       struct neu_extent size, bool hdr)
{
	(void)gpu;
	(void)size;
	(void)hdr;
	*out = NULL;
	use[0] = 0;
	use[1] = 0;
}
