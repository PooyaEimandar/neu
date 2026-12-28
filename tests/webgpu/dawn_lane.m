#include "dawn_lane.h"

#include "neu/base/mem.h"

/* Buffers */

static bool same_form(const struct neu_wgsl_slot *a,
		      const struct neu_wgsl_slot *b)
{
	if (!a || !b)
		return a == b;
	return (a->kind == NEU_WGSL_UNIFORM) == (b->kind == NEU_WGSL_UNIFORM) &&
	       a->bytes == b->bytes && a->widened == b->widened &&
	       a->element == b->element && a->runs == b->runs;
}

/* From one row of @memory to the next on Dawn, or 0 as in job.h. */
static size_t dawn_step(const struct job_memory *memory)
{
	return roundup_to(memory->step, DAWN_OFFSET_ALIGNMENT);
}

/* Copy @memory, whose rows are some bytes apart on each side. */
static void copy_rows(const struct job_memory *memory, u8 *to, size_t to_step,
		      const u8 *from, size_t from_step)
{
	const size_t row = memory->step ?: memory->size;
	size_t at;

	for (at = 0; at < memory->size; at += row) {
		memcpy(to, from, row);
		to += to_step;
		from += from_step;
	}
}

static size_t copy_size(const struct dawn_copy *copy,
			const struct job_memory *memory)
{
	const struct neu_wgsl_slot *slot = copy->slot;

	if (memory->step)
		return memory->size / memory->step * dawn_step(memory);
	/* Whole elements for any slot: neu_wgsl_bytes() says why. */
	if (!slot)
		return DIV_ROUND_UP(memory->size, 16) * 16;
	if (slot->kind == NEU_WGSL_UNIFORM)
		return slot->bytes;
	return neu_wgsl_bytes(slot, memory->size - copy->offset);
}

/* Put the memory of the job into the copy, in the copy's form. */
static void fill_copy(struct dawn_lane *lane, const struct dawn_copy *copy)
{
	const struct job_memory *memory = &lane->job->memories[copy->memory];
	const u8 *from = memory->data + copy->offset;
	const size_t left = memory->size - copy->offset;
	u8 *data __free(free) = neu_zalloc(copy->size + 4);

	if (!copy->slot)
		copy_rows(memory, data, dawn_step(memory), memory->data,
			  memory->step);
	else if (copy->slot->kind == NEU_WGSL_UNIFORM)
		memcpy(data, from, min(left, copy->size));
	else
		neu_wgsl_widen(data, copy->slot, from, left);
	wgpuQueueWriteBuffer(lane->dawn->queue, copy->buffer, 0, data,
			     copy->size);
}

/* The copy of a memory in the form of @slot, which is made if there is none. */
static struct dawn_copy *find_copy(struct dawn_lane *lane, s32 memory,
				   size_t offset,
				   const struct neu_wgsl_slot *slot, bool alone)
{
	const WGPUBufferUsage usage =
		WGPUBufferUsage_Storage | WGPUBufferUsage_Uniform |
		WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst |
		WGPUBufferUsage_CopySrc;
	struct dawn_copy *copy;
	size_t i;

	for (i = 0; i < lane->nr_copies && !alone; i++) {
		copy = &lane->copies[i];
		if (!copy->alone && copy->memory == memory &&
		    copy->offset == offset && same_form(copy->slot, slot))
			return copy;
	}
	lane->copies = neu_grow(lane->copies, &lane->cap_copies,
				lane->nr_copies + 1, sizeof(*lane->copies));
	copy = &lane->copies[lane->nr_copies++];
	*copy = (struct dawn_copy){
		.memory = memory,
		.offset = offset,
		.slot = slot,
		.alone = alone,
	};
	copy->size = copy_size(copy, &lane->job->memories[memory]);
	copy->buffer = dawn_buffer(lane->dawn, copy->size, usage);
	fill_copy(lane, copy);
	return copy;
}

/* Whether another slot of the same stage writes the memory. */
static bool written_elsewhere(const struct neu_wgsl_entry *entry,
			      const struct job_binds *binds,
			      const struct neu_wgsl_slot *slot)
{
	const s32 memory = binds->buffers[slot->metal].memory;
	const struct neu_wgsl_slot *other;
	u32 i;

	for (i = 0; i < entry->nr_slots; i++) {
		other = &entry->slots[i];
		if (other != slot && other->kind == NEU_WGSL_STORAGE &&
		    binds->buffers[other->metal].memory == memory)
			return true;
	}
	return false;
}

static void bind_buffer(WGPUBindGroupEntry *entry, struct dawn_lane *lane,
			const struct neu_wgsl_entry *stage,
			const struct job_binds *binds,
			const struct neu_wgsl_slot *slot)
{
	const s32 memory = binds->buffers[slot->metal].memory;
	size_t offset = binds->buffers[slot->metal].offset;
	struct dawn_copy *copy;
	bool alone;

	if (memory == JOB_NONE) {
		lane->notes.empty++;
		entry->buffer = lane->nothing;
		entry->size = slot->kind == NEU_WGSL_UNIFORM ? slot->bytes :
							       WGPU_WHOLE_SIZE;
		return;
	}
	/* Rows are for a kernel that has all of them, as they are. */
	BUG_ON(lane->job->memories[memory].step && (offset || slot->widened));
	if (offset % DAWN_OFFSET_ALIGNMENT)
		lane->notes.offsets++;
	/* WebGPU allows no reads beside writes to the same buffer. */
	alone = slot->kind != NEU_WGSL_UNIFORM &&
		written_elsewhere(stage, binds, slot);
	lane->notes.aliases += alone;
	if (slot->kind != NEU_WGSL_UNIFORM && !slot->widened &&
	    offset % DAWN_OFFSET_ALIGNMENT == 0) {
		copy = find_copy(lane, memory, 0, NULL, alone);
	} else {
		copy = find_copy(lane, memory, offset, slot, alone);
		offset = 0;
	}
	copy->written |= slot->kind == NEU_WGSL_STORAGE;
	entry->buffer = copy->buffer;
	entry->offset = offset;
	entry->size = copy->size - offset;
}

/* Textures */

static WGPUTexture make_texture(struct dawn_lane *lane,
				const struct job_image *image)
{
	WGPUTextureDescriptor desc = {
		.usage = WGPUTextureUsage_CopyDst | WGPUTextureUsage_CopySrc,
		.dimension = image->shape == MTLTextureType3D ?
				     WGPUTextureDimension_3D :
				     WGPUTextureDimension_2D,
		.size = { image->width, image->height,
			  image->depth * image->layers },
		.format = image->here->wgpu,
		.mipLevelCount = image->levels,
		.sampleCount = 1,
	};

	/* As Metal has it, for the times: more uses can make reads slower. */
	if (image->usage & MTLTextureUsageShaderRead)
		desc.usage |= WGPUTextureUsage_TextureBinding;
	if (image->written && image->usage & MTLTextureUsageShaderWrite)
		desc.usage |= WGPUTextureUsage_StorageBinding;
	if (image->usage & MTLTextureUsageRenderTarget ||
	    image->format->metal == MTLPixelFormatDepth32Float)
		desc.usage |= WGPUTextureUsage_RenderAttachment;
	return wgpuDeviceCreateTexture(lane->dawn->device, &desc);
}

static WGPUTextureView whole_view(WGPUTexture texture)
{
	return wgpuTextureCreateView(texture, NULL);
}

/*
 * WebGPU copies no bytes into a depth texture. Draw the depth instead, over
 * the whole texture, from one that holds it as a color.
 */
static void fill_depth(struct dawn_lane *lane, WGPUTexture texture,
		       const struct job_image *image)
{
	static const char text[] =
		"@group(0) @binding(0) var source: texture_2d<f32>;\n"
		"@vertex fn corner(@builtin(vertex_index) i: u32)\n"
		"    -> @builtin(position) vec4<f32> {\n"
		"    return vec4<f32>(f32(i & 1u) * 4.0 - 1.0,\n"
		"                     f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);\n"
		"}\n"
		"@fragment fn depth(@builtin(position) at: vec4<f32>)\n"
		"    -> @builtin(frag_depth) f32 {\n"
		"    return textureLoad(source, vec2<u32>(at.xy), 0).x;\n"
		"}\n";
	const WGPUDevice device = lane->dawn->device;
	const WGPUShaderSourceWGSL source = {
		.chain.sType = WGPUSType_ShaderSourceWGSL,
		.code = { .data = text, .length = WGPU_STRLEN },
	};
	const WGPUShaderModuleDescriptor desc = {
		.nextInChain = (WGPUChainedStruct *)&source,
	};
	const WGPUShaderModule module =
		wgpuDeviceCreateShaderModule(device, &desc);
	/* The only entry point of its stage. */
	const WGPUStringView only = { .length = WGPU_STRLEN };
	const WGPUFragmentState fragment = { .module = module,
					     .entryPoint = only };
	const WGPUDepthStencilState state = {
		.format = WGPUTextureFormat_Depth32Float,
		.depthWriteEnabled = WGPUOptionalBool_True,
		.depthCompare = WGPUCompareFunction_Always,
	};
	const WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(
		device,
		&(WGPURenderPipelineDescriptor){
			.vertex = { .module = module, .entryPoint = only },
			.primitive.topology =
				WGPUPrimitiveTopology_TriangleList,
			.depthStencil = &state,
			.multisample = { .count = 1, .mask = ~0u },
			.fragment = &fragment,
		});
	const WGPUExtent3D size = { image->width, image->height, 1 };
	const WGPUTexture color = wgpuDeviceCreateTexture(
		device, &(WGPUTextureDescriptor){
				.usage = WGPUTextureUsage_CopyDst |
					 WGPUTextureUsage_TextureBinding,
				.dimension = WGPUTextureDimension_2D,
				.size = size,
				.format = WGPUTextureFormat_R32Float,
				.mipLevelCount = 1,
				.sampleCount = 1,
			});
	const WGPUTexelCopyTextureInfo to = { .texture = color };
	const WGPUTexelCopyBufferLayout layout = {
		.bytesPerRow = image->width * 4,
		.rowsPerImage = image->height,
	};
	const WGPUTextureView from = whole_view(color);
	const WGPUTextureView into = whole_view(texture);
	const WGPUBindGroupLayout groups =
		wgpuRenderPipelineGetBindGroupLayout(pipeline, 0);
	const WGPUBindGroupEntry entry = { .textureView = from };
	const WGPUBindGroup group = wgpuDeviceCreateBindGroup(
		device, &(WGPUBindGroupDescriptor){ .layout = groups,
						    .entryCount = 1,
						    .entries = &entry });
	const WGPURenderPassDepthStencilAttachment target = {
		.view = into,
		.depthLoadOp = WGPULoadOp_Clear,
		.depthStoreOp = WGPUStoreOp_Store,
	};
	const WGPURenderPassDescriptor pass = { .depthStencilAttachment =
							&target };
	const WGPUCommandEncoder encoder =
		wgpuDeviceCreateCommandEncoder(device, NULL);
	WGPURenderPassEncoder draw;

	wgpuQueueWriteTexture(lane->dawn->queue, &to, image->data, image->size,
			      &layout, &size);
	draw = wgpuCommandEncoderBeginRenderPass(encoder, &pass);
	wgpuRenderPassEncoderSetPipeline(draw, pipeline);
	wgpuRenderPassEncoderSetBindGroup(draw, 0, group, 0, NULL);
	wgpuRenderPassEncoderDraw(draw, 3, 1, 0, 0);
	wgpuRenderPassEncoderEnd(draw);
	dawn_submit(lane->dawn, encoder);
	wgpuRenderPassEncoderRelease(draw);
	wgpuBindGroupRelease(group);
	wgpuBindGroupLayoutRelease(groups);
	wgpuTextureViewRelease(into);
	wgpuTextureViewRelease(from);
	wgpuTextureRelease(color);
	wgpuRenderPipelineRelease(pipeline);
	wgpuShaderModuleRelease(module);
}

static void fill_texture(struct dawn_lane *lane, WGPUTexture texture,
			 const struct job_image *image)
{
	const size_t bytes = job_image_size(image, image->here);
	u8 *data __free(free) = neu_alloc(bytes);
	const struct job_format *f = image->here;
	WGPUTexelCopyTextureInfo to = { .texture = texture };
	WGPUTexelCopyBufferLayout layout;
	struct job_level l;
	WGPUExtent3D size;
	size_t at = 0;

	if (image->format->metal == MTLPixelFormatDepth32Float) {
		fill_depth(lane, texture, image);
		return;
	}
	job_convert(data, f, image->data, image->format, image);
	for (; to.mipLevel < image->levels; to.mipLevel++) {
		l = job_level(image, to.mipLevel, f);
		layout = (WGPUTexelCopyBufferLayout){
			.bytesPerRow = (u32)l.row,
			.rowsPerImage = (u32)l.rows,
		};
		/* The small levels of blocks count as whole blocks. */
		size = (WGPUExtent3D){
			DIV_ROUND_UP(l.width, f->block) * f->block,
			DIV_ROUND_UP(l.height, f->block) * f->block,
			l.depth * image->layers,
		};
		wgpuQueueWriteTexture(lane->dawn->queue, &to, data + at, l.size,
				      &layout, &size);
		at += l.size;
	}
}

/* A small black texture for a slot that the job leaves empty. */
static WGPUTexture empty_texture(struct dawn_lane *lane,
				 const struct neu_wgsl_slot *slot)
{
	const bool volume = slot->dimension == WGPUTextureViewDimension_3D;
	const bool cube = slot->dimension == WGPUTextureViewDimension_Cube;
	const WGPUTextureDescriptor desc = {
		.usage = slot->kind == NEU_WGSL_STORAGE_TEXTURE ?
				 WGPUTextureUsage_StorageBinding :
				 WGPUTextureUsage_TextureBinding,
		.dimension = volume ? WGPUTextureDimension_3D :
				      WGPUTextureDimension_2D,
		.size = { 1, 1, cube ? 6 : 1 },
		.format = slot->format ?:
				  slot->sample == WGPUTextureSampleType_Depth ?
				  WGPUTextureFormat_Depth32Float :
			  slot->sample == WGPUTextureSampleType_Uint ?
				  WGPUTextureFormat_R32Uint :
				  WGPUTextureFormat_RGBA8Unorm,
		.mipLevelCount = 1,
		.sampleCount = 1,
	};

	lane->notes.empty++;
	return wgpuDeviceCreateTexture(lane->dawn->device, &desc);
}

static WGPUTextureView bind_texture(struct dawn_lane *lane,
				    const struct job_binds *binds,
				    const struct neu_wgsl_slot *slot)
{
	const s32 which = binds->textures[slot->metal];
	const bool written = slot->kind == NEU_WGSL_STORAGE_TEXTURE;
	const WGPUTextureViewDescriptor desc = {
		.dimension = slot->dimension,
		.mipLevelCount = written ? 1 : WGPU_MIP_LEVEL_COUNT_UNDEFINED,
		.arrayLayerCount = WGPU_ARRAY_LAYER_COUNT_UNDEFINED,
	};
	WGPUTextureView view;
	WGPUTexture texture;

	if (which != JOB_NONE)
		return wgpuTextureCreateView(lane->textures[which], &desc);
	texture = empty_texture(lane, slot);
	view = wgpuTextureCreateView(texture, &desc);
	wgpuTextureRelease(texture);
	return view;
}

/* Programs and their bindings */

static WGPUBlendFactor blend_factor(MTLBlendFactor factor)
{
	switch (factor) {
	case MTLBlendFactorZero:
		return WGPUBlendFactor_Zero;
	case MTLBlendFactorOne:
		return WGPUBlendFactor_One;
	case MTLBlendFactorSourceAlpha:
		return WGPUBlendFactor_SrcAlpha;
	case MTLBlendFactorOneMinusSourceAlpha:
		return WGPUBlendFactor_OneMinusSrcAlpha;
	default:
		BUG();
	}
}

static WGPUBlendState blend_state(MTLRenderPipelineColorAttachmentDescriptor *c)
{
	return (WGPUBlendState){
		.color = { WGPUBlendOperation_Add,
			   blend_factor(c.sourceRGBBlendFactor),
			   blend_factor(c.destinationRGBBlendFactor) },
		.alpha = { WGPUBlendOperation_Add,
			   blend_factor(c.sourceAlphaBlendFactor),
			   blend_factor(c.destinationAlphaBlendFactor) },
	};
}

static int build_draw(struct dawn_program *program, struct dawn_lane *lane,
		      const struct job_draw *draw, struct neu_err *err)
{
	const struct job_target *into = &lane->job->target;
	MTLRenderPipelineColorAttachmentDescriptor *c =
		draw->program->descriptor.colorAttachments[0];
	const struct job_format *color = job_format(c.pixelFormat);
	const WGPUBlendState blend = blend_state(c);
	const struct dawn_target target = {
		.color = color ? color->wgpu : WGPUTextureFormat_Undefined,
		.blend = c.blendingEnabled ? &blend : NULL,
		/* All four or none: the bits of the two APIs differ. */
		.mask = c.writeMask ? WGPUColorWriteMask_All :
				      WGPUColorWriteMask_None,
		.depth = into->has_depth ? WGPUTextureFormat_Depth32Float :
					   WGPUTextureFormat_Undefined,
		.depth_write = draw->depth_write,
		/* The same order, and WebGPU's starts with "undefined". */
		.compare = (WGPUCompareFunction)(draw->compare + 1),
		.samples = into->samples,
		.cull = draw->cull == MTLCullModeNone  ? WGPUCullMode_None :
			draw->cull == MTLCullModeFront ? WGPUCullMode_Front :
							 WGPUCullMode_Back,
		.front = draw->front == MTLWindingClockwise ? WGPUFrontFace_CW :
							      WGPUFrontFace_CCW,
	};
	const struct neu_wgsl_entry *vertex =
		job_entry(draw->program, 0, lane->text);

	if (!vertex)
		return neu_fail(err, -ENOENT, "No %s in the table",
				draw->program->names[0]);
	return dawn_build_render(program, lane->dawn, vertex,
				 job_entry(draw->program, 1, lane->text),
				 &target, err);
}

static bool same_state(const struct job_draw *a, const struct job_draw *b)
{
	return a->program == b->program && a->compare == b->compare &&
	       a->depth_write == b->depth_write && a->cull == b->cull &&
	       a->front == b->front;
}

static int build_programs(struct dawn_lane *lane, struct neu_err *err)
{
	const struct job *job = lane->job;
	const struct neu_wgsl_entry *kernel;
	size_t i;
	u32 k;
	int ret;

	if (job->kernel) {
		kernel = job_entry(job->kernel, 0, lane->text);
		if (!kernel)
			return neu_fail(err, -ENOENT, "No %s in the table",
					job->kernel->names[0]);
		lane->nr_built = 1;
		return dawn_build_compute(&lane->built[0].program, lane->dawn,
					  kernel, err);
	}
	for (i = 0; i < job->nr_draws; i++) {
		for (k = 0; k < lane->nr_built; k++)
			if (same_state(lane->built[k].draw, &job->draws[i]))
				break;
		lane->programs[i] = k;
		if (k < lane->nr_built)
			continue;
		lane->nr_built++;
		lane->built[k].draw = &job->draws[i];
		ret = build_draw(&lane->built[k].program, lane, &job->draws[i],
				 err);
		if (ret)
			return ret;
	}
	return 0;
}

/* The bind groups of one dispatch or draw: its stages' slots, group by group. */
static void bind_slots(WGPUBindGroup out[NEU_WGSL_GROUPS],
		       struct dawn_lane *lane,
		       const struct dawn_program *program,
		       const struct job_binds *binds)
{
	WGPUBindGroupEntry entries[128];
	WGPUBindGroupDescriptor desc = { .entries = entries };
	const struct neu_wgsl_entry *stage;
	const struct neu_wgsl_slot *slot;
	WGPUBindGroupEntry *e;
	u32 g, s, i, n;

	for (g = 0; g < NEU_WGSL_GROUPS; g++) {
		n = 0;
		for (s = 0; s < 2; s++) {
			stage = program->stages[s];
			for (i = 0; stage && i < stage->nr_slots; i++) {
				slot = &stage->slots[i];
				if (slot->group != g)
					continue;
				BUG_ON(n == ARRAY_SIZE(entries));
				e = &entries[n++];
				*e = (WGPUBindGroupEntry){
					.binding = slot->binding,
				};
				if (slot->kind == NEU_WGSL_SAMPLER)
					e->sampler = dawn_sampler(
						lane->dawn, &slot->sampler);
				else if (slot->group == NEU_WGSL_TEXTURES)
					e->textureView = bind_texture(
						lane, &binds[s], slot);
				else
					bind_buffer(e, lane, stage, &binds[s],
						    slot);
			}
		}
		desc.layout = program->groups[g];
		desc.entryCount = n;
		out[g] = wgpuDeviceCreateBindGroup(lane->dawn->device, &desc);
		for (i = 0; i < n; i++) {
			if (entries[i].sampler)
				wgpuSamplerRelease(entries[i].sampler);
			if (entries[i].textureView)
				wgpuTextureViewRelease(entries[i].textureView);
		}
	}
}

/* A target that nobody reads. */
static WGPUTexture make_target(const struct dawn_lane *lane,
			       WGPUTextureFormat format)
{
	const struct job_target *target = &lane->job->target;
	const WGPUTextureDescriptor desc = {
		.usage = WGPUTextureUsage_RenderAttachment,
		.dimension = WGPUTextureDimension_2D,
		.size = { target->width, target->height, 1 },
		.format = format,
		.mipLevelCount = 1,
		.sampleCount = target->samples,
	};

	return wgpuDeviceCreateTexture(lane->dawn->device, &desc);
}

static void make_targets(struct dawn_lane *lane)
{
	const struct job_target *target = &lane->job->target;

	if (target->color != JOB_NONE && target->samples > 1)
		lane->samples = make_target(
			lane, lane->job->images[target->color].here->wgpu);
	if (target->has_depth && target->depth == JOB_NONE)
		lane->depth = make_target(lane, WGPUTextureFormat_Depth32Float);
}

static int make_all(struct dawn_lane *lane, struct neu_err *err)
{
	const struct job *job = lane->job;
	size_t i;
	int ret;

	lane->nothing =
		dawn_buffer(lane->dawn, 65536,
			    WGPUBufferUsage_Storage | WGPUBufferUsage_Uniform);
	for (i = 0; i < job->nr_images; i++) {
		lane->textures[i] = make_texture(lane, &job->images[i]);
		ret = dawn_errors(lane->dawn, "making a texture", err);
		if (ret)
			return ret;
		fill_texture(lane, lane->textures[i], &job->images[i]);
	}
	ret = dawn_errors(lane->dawn, "filling a texture", err);
	if (!ret)
		ret = build_programs(lane, err);
	if (ret)
		return ret;
	if (job->kernel)
		bind_slots(lane->groups[0], lane, &lane->built[0].program,
			   &job->binds);
	else
		make_targets(lane);
	for (i = 0; i < job->nr_draws; i++) {
		bind_slots(lane->groups[i], lane,
			   &lane->built[lane->programs[i]].program,
			   job->draws[i].binds);
		if (job->draws[i].indices != JOB_NONE)
			find_copy(lane, job->draws[i].indices, 0, NULL, false);
	}
	return dawn_errors(lane->dawn,
			   job->kernel ? job->kernel->names[0] : "the pass",
			   err);
}

int dawn_lane_open(struct dawn_lane *lane, const struct job *job,
		   struct dawn *dawn, const char *text, struct neu_err *err)
{
	int ret;

	*lane = (struct dawn_lane){
		.job = job,
		.text = text,
		.dawn = dawn,
		.textures = neu_zalloc_array(job->nr_images + 1,
					     sizeof(*lane->textures)),
		.built = neu_zalloc_array(job->nr_draws + 1,
					  sizeof(*lane->built)),
		.groups = neu_zalloc_array(job->nr_draws + 1,
					   sizeof(*lane->groups)),
		.programs = neu_zalloc_array(job->nr_draws + 1,
					     sizeof(*lane->programs)),
	};
	ret = make_all(lane, err);
	if (ret)
		dawn_lane_close(lane);
	return ret;
}

static void drop_texture(WGPUTexture texture)
{
	if (!texture)
		return;
	/* At once: the garbage of a frame's jobs would fill the memory. */
	wgpuTextureDestroy(texture);
	wgpuTextureRelease(texture);
}

static void drop_buffer(WGPUBuffer buffer)
{
	if (!buffer)
		return;
	wgpuBufferDestroy(buffer);
	wgpuBufferRelease(buffer);
}

void dawn_lane_close(struct dawn_lane *lane)
{
	const struct job *job = lane->job;
	size_t i;
	u32 g;

	for (i = 0; lane->groups && i < job->nr_draws + 1; i++)
		for (g = 0; g < NEU_WGSL_GROUPS; g++)
			if (lane->groups[i][g])
				wgpuBindGroupRelease(lane->groups[i][g]);
	for (i = 0; i < lane->nr_built; i++)
		dawn_drop_program(&lane->built[i].program);
	for (i = 0; i < lane->nr_copies; i++)
		drop_buffer(lane->copies[i].buffer);
	for (i = 0; lane->textures && i < job->nr_images; i++)
		drop_texture(lane->textures[i]);
	drop_texture(lane->samples);
	drop_texture(lane->depth);
	drop_buffer(lane->nothing);
	free(lane->copies);
	free(lane->textures);
	free(lane->built);
	free(lane->groups);
	free(lane->programs);
	*lane = (struct dawn_lane){};
}

/* The work */

static void dispatch(const struct dawn_lane *lane, WGPUCommandEncoder encoder,
		     u32 times)
{
	const struct dawn_program *program = &lane->built[0].program;
	const u16 *group = program->stages[0]->workgroup;
	const struct job *job = lane->job;
	const WGPUPassTimestampWrites ticks = {
		.querySet = lane->dawn->ticks,
		.beginningOfPassWriteIndex = 0,
		.endOfPassWriteIndex = 1,
	};
	const WGPUComputePassDescriptor desc = {
		.timestampWrites = ticks.querySet ? &ticks : NULL,
	};
	const WGPUComputePassEncoder pass =
		wgpuCommandEncoderBeginComputePass(encoder, &desc);
	u32 i;

	wgpuComputePassEncoderSetPipeline(pass, program->compute);
	for (i = 0; i < NEU_WGSL_GROUPS; i++)
		wgpuComputePassEncoderSetBindGroup(pass, i, lane->groups[0][i],
						   0, NULL);
	/* The shader may have smaller groups, which divide Metal's. */
	for (i = 0; i < times; i++)
		wgpuComputePassEncoderDispatchWorkgroups(
			pass,
			(u32)(job->groups.width * job->group.width / group[0]),
			(u32)(job->groups.height * job->group.height /
			      group[1]),
			(u32)(job->groups.depth * job->group.depth / group[2]));
	wgpuComputePassEncoderEnd(pass);
	wgpuComputePassEncoderRelease(pass);
}

static WGPURenderPassEncoder begin_pass(const struct dawn_lane *lane,
					WGPUCommandEncoder encoder, bool first,
					bool last)
{
	const struct job_target *target = &lane->job->target;
	const WGPUPassTimestampWrites ticks = {
		.querySet = lane->dawn->ticks,
		.beginningOfPassWriteIndex =
			first ? 0 : WGPU_QUERY_SET_INDEX_UNDEFINED,
		.endOfPassWriteIndex = last ? 1 :
					      WGPU_QUERY_SET_INDEX_UNDEFINED,
	};
	WGPURenderPassColorAttachment color = {
		.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
		.loadOp = WGPULoadOp_Clear,
		.clearValue = { target->clear.red, target->clear.green,
				target->clear.blue, target->clear.alpha },
	};
	WGPURenderPassDepthStencilAttachment depth = {
		.depthLoadOp = WGPULoadOp_Clear,
		.depthStoreOp = target->depth == JOB_NONE ?
					WGPUStoreOp_Discard :
					WGPUStoreOp_Store,
		.depthClearValue = (float)target->clear_depth,
	};
	const WGPURenderPassDescriptor desc = {
		.colorAttachmentCount = target->color != JOB_NONE,
		.colorAttachments = &color,
		.depthStencilAttachment = target->has_depth ? &depth : NULL,
		.timestampWrites = ticks.querySet && (first || last) ? &ticks :
								       NULL,
	};
	WGPURenderPassEncoder pass;
	WGPUTextureView image = NULL;

	if (target->color != JOB_NONE)
		image = whole_view(lane->textures[target->color]);
	color.view = image;
	color.storeOp = WGPUStoreOp_Store;
	if (lane->samples) {
		color.view = whole_view(lane->samples);
		color.resolveTarget = image;
		color.storeOp = WGPUStoreOp_Discard;
	}
	if (target->has_depth)
		depth.view = whole_view(lane->depth ?:
						lane->textures[target->depth]);
	pass = wgpuCommandEncoderBeginRenderPass(encoder, &desc);
	if (lane->samples)
		wgpuTextureViewRelease(color.view);
	if (image)
		wgpuTextureViewRelease(image);
	if (depth.view)
		wgpuTextureViewRelease(depth.view);
	return pass;
}

static void draw(struct dawn_lane *lane, WGPURenderPassEncoder pass, size_t i)
{
	const struct job_target *target = &lane->job->target;
	const struct job_draw *d = &lane->job->draws[i];
	const MTLViewport *v = &d->viewport;
	const struct dawn_copy *indices;
	u32 g;

	wgpuRenderPassEncoderSetPipeline(
		pass, lane->built[lane->programs[i]].program.render);
	for (g = 0; g < NEU_WGSL_GROUPS; g++)
		wgpuRenderPassEncoderSetBindGroup(pass, g, lane->groups[i][g],
						  0, NULL);
	wgpuRenderPassEncoderSetViewport(pass, (float)v->originX,
					 (float)v->originY, (float)v->width,
					 (float)v->height, (float)v->znear,
					 (float)v->zfar);
	if (d->has_scissor)
		wgpuRenderPassEncoderSetScissorRect(pass, (u32)d->scissor.x,
						    (u32)d->scissor.y,
						    (u32)d->scissor.width,
						    (u32)d->scissor.height);
	else
		wgpuRenderPassEncoderSetScissorRect(pass, 0, 0, target->width,
						    target->height);
	if (d->indices == JOB_NONE) {
		wgpuRenderPassEncoderDraw(pass, d->count, d->instances,
					  d->start, 0);
		return;
	}
	indices = find_copy(lane, d->indices, 0, NULL, false);
	wgpuRenderPassEncoderSetIndexBuffer(pass, indices->buffer,
					    WGPUIndexFormat_Uint32,
					    d->indices_at, WGPU_WHOLE_SIZE);
	wgpuRenderPassEncoderDrawIndexed(pass, d->count, d->instances, d->start,
					 0, 0);
}

/* Put back what the last run wrote over. */
static void refill(struct dawn_lane *lane)
{
	const struct job *job = lane->job;
	size_t i;

	for (i = 0; i < lane->nr_copies; i++)
		if (lane->copies[i].written)
			fill_copy(lane, &lane->copies[i]);
	for (i = 0; job->kernel && i < job->nr_images; i++)
		if (job->images[i].written)
			fill_texture(lane, lane->textures[i], &job->images[i]);
}

int dawn_lane_run(double *us, struct dawn_lane *lane, u32 times,
		  struct neu_err *err)
{
	const struct job *job = lane->job;
	WGPURenderPassEncoder pass;
	WGPUCommandEncoder encoder;
	size_t i;
	u32 k;
	int ret;

	if (us && !lane->dawn->ticks)
		return neu_fail(err, -EOPNOTSUPP,
				"GPU timing requires WebGPU timestamp queries");
	refill(lane);
	wgpuQueueSubmit(lane->dawn->queue, 0, NULL);
	ret = dawn_finish(lane->dawn, err);
	if (ret)
		return ret;
	encoder = wgpuDeviceCreateCommandEncoder(lane->dawn->device, NULL);
	if (job->kernel)
		dispatch(lane, encoder, times);
	for (k = 0; !job->kernel && k < times; k++) {
		pass = begin_pass(lane, encoder, k == 0, k == times - 1);
		for (i = 0; i < job->nr_draws; i++)
			draw(lane, pass, i);
		wgpuRenderPassEncoderEnd(pass);
		wgpuRenderPassEncoderRelease(pass);
	}
	dawn_submit(lane->dawn, encoder);
	ret = dawn_finish(lane->dawn, err);
	if (!ret && us)
		ret = dawn_time(us, lane->dawn, err);
	return ret;
}

static int read_texture(u8 *to, struct dawn_lane *lane, size_t which,
			struct neu_err *err)
{
	const struct job_image *image = &lane->job->images[which];
	const struct job_format *f = image->here;
	const size_t size = job_image_size(image, f);
	u8 *data __free(free) = neu_alloc(size);
	WGPUTexelCopyTextureInfo from = { .texture = lane->textures[which] };
	WGPUTexelCopyBufferInfo into = {};
	WGPUCommandEncoder encoder;
	struct job_level l;
	size_t pitch, rows, row;
	size_t at = 0;
	WGPUExtent3D extent;
	int ret;

	for (; from.mipLevel < image->levels; from.mipLevel++) {
		l = job_level(image, from.mipLevel, f);
		pitch = DIV_ROUND_UP(l.row, DAWN_ROW_ALIGNMENT) *
			DAWN_ROW_ALIGNMENT;
		rows = l.rows * l.depth * image->layers;

		u8 *padded __free(free) = neu_alloc(pitch * rows);

		into = (WGPUTexelCopyBufferInfo){
			.layout = { .bytesPerRow = (u32)pitch,
				    .rowsPerImage = (u32)l.rows },
			.buffer = dawn_buffer(lane->dawn, pitch * rows,
					      WGPUBufferUsage_CopyDst |
						      WGPUBufferUsage_CopySrc),
		};
		extent = (WGPUExtent3D){ l.width, l.height,
					 l.depth * image->layers };
		encoder = wgpuDeviceCreateCommandEncoder(lane->dawn->device,
							 NULL);
		wgpuCommandEncoderCopyTextureToBuffer(encoder, &from, &into,
						      &extent);
		dawn_submit(lane->dawn, encoder);
		ret = dawn_read_buffer(padded, lane->dawn, into.buffer,
				       pitch * rows, err);
		drop_buffer(into.buffer);
		if (ret)
			return ret;
		for (row = 0; row < rows; row++, at += l.row)
			memcpy(data + at, padded + row * pitch, l.row);
	}
	job_convert(to, image->format, data, f, image);
	return 0;
}

static int read_copy(u8 *to, struct dawn_lane *lane,
		     const struct dawn_copy *copy, struct neu_err *err)
{
	const struct job_memory *memory = &lane->job->memories[copy->memory];
	u8 *data __free(free) = neu_alloc(copy->size);
	int ret;

	ret = dawn_read_buffer(data, lane->dawn, copy->buffer, copy->size, err);
	if (ret)
		return ret;
	if (copy->slot)
		neu_wgsl_narrow(to + copy->offset, copy->slot, data,
				memory->size - copy->offset);
	else
		copy_rows(memory, to, memory->step, data, dawn_step(memory));
	return 0;
}

int dawn_lane_read(struct job_result *result, struct dawn_lane *lane,
		   struct neu_err *err)
{
	const struct job *job = lane->job;
	const struct dawn_copy *copy;
	size_t i;
	int ret = 0;

	for (i = 0; i < lane->nr_copies && !ret; i++) {
		copy = &lane->copies[i];
		if (copy->written)
			ret = read_copy(result->memories[copy->memory], lane,
					copy, err);
	}
	for (i = 0; i < job->nr_images && !ret; i++)
		if (job->images[i].written)
			ret = read_texture(result->images[i], lane, i, err);
	return ret;
}
