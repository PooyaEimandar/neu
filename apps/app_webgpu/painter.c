/* The kernel and the triangle that put a frame on the screen. */
#include "painter.h"

#include "neu/base/bug.h"
#include "neu/base/embed.h"
#include "neu/gpu/webgpu/device.h"
#include "neu/scale/scale.h"

NEU_EMBED(neu_embed_present_wgsl);

/* The bytes of a frame, RGB24 in a word for each pixel. */
#define FRAME_BYTES \
	((size_t)NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT * NEU_PIXEL_BYTES)
#define PREVIEW_BYTES \
	((size_t)NEU_PREVIEW_WIDTH * NEU_PREVIEW_HEIGHT * NEU_PIXEL_BYTES)

/* Bind @entries as group @group of the kernel. */
static WGPUBindGroup bind(const struct player_painter *painter, u32 group,
			  const WGPUBindGroupEntry *entries, size_t nr)
{
	const WGPUBindGroupLayout layout =
		wgpuComputePipelineGetBindGroupLayout(painter->kernel, group);
	WGPUBindGroup made;

	made = wgpuDeviceCreateBindGroup(
		painter->device->device,
		&(WGPUBindGroupDescriptor){ .layout = layout,
					    .entryCount = nr,
					    .entries = entries });
	wgpuBindGroupLayoutRelease(layout);
	return made;
}

/* The kernel, as tools/wgsl.py translated it. */
static void build_kernel(struct player_painter *painter)
{
	const char *name = "display_rgb";
	WGPUShaderModule module;

	painter->entry = neu_wgsl_find("present", name);
	BUG_ON(!painter->entry);
	module = neu_webgpu_module(painter->device, name, painter->entry->text);
	painter->kernel = wgpuDeviceCreateComputePipeline(
		painter->device->device,
		&(WGPUComputePipelineDescriptor){
			.label = neu_webgpu_text(name),
			.compute = { .module = module,
				     .entryPoint = neu_webgpu_text(name) } });
	wgpuShaderModuleRelease(module);
}

/* What the kernel gets as its options in each case, so no frame writes it. */
static void build_options(struct player_painter *painter)
{
	const struct neu_webgpu_device *device = painter->device;
	const WGPUBuffer buffer = neu_webgpu_buffer(
		device, 4 * NEU_OFFSET_STEP,
		WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
	u32 menu, preview;

	for (menu = 0; menu < 2; menu++) {
		for (preview = 0; preview < 2; preview++) {
			const u32 values[4] = { menu, NEU_OUTPUT_WIDTH,
						preview };
			const WGPUBindGroupEntry entry = {
				.binding = 1,
				.buffer = buffer,
				.offset =
					(2 * menu + preview) * NEU_OFFSET_STEP,
				.size = sizeof(values),
			};

			wgpuQueueWriteBuffer(device->queue, buffer,
					     entry.offset, values,
					     sizeof(values));
			painter->options[menu][preview] =
				bind(painter, NEU_WGSL_UNIFORMS, &entry, 1);
		}
	}
	wgpuBufferRelease(buffer);
}

static void build_triangle(struct player_painter *painter)
{
	const WGPUShaderModule module =
		neu_webgpu_module(painter->device, "present",
				  NEU_EMBED_BYTES(neu_embed_present_wgsl));
	const WGPUColorTargetState target = {
		.format = WGPUTextureFormat_BGRA8Unorm,
		.writeMask = WGPUColorWriteMask_All,
	};
	const WGPUFragmentState fragment = {
		.module = module,
		.entryPoint = neu_webgpu_text("texel"),
		.targetCount = 1,
		.targets = &target,
	};

	painter->triangle = wgpuDeviceCreateRenderPipeline(
		painter->device->device,
		&(WGPURenderPipelineDescriptor){
			.label = neu_webgpu_text("present"),
			.vertex = { .module = module,
				    .entryPoint = neu_webgpu_text("corner") },
			.primitive.topology =
				WGPUPrimitiveTopology_TriangleList,
			.multisample = { .count = 1, .mask = UINT32_MAX },
			.fragment = &fragment });
	wgpuShaderModuleRelease(module);
}

/* The picture, which the kernel writes and the triangle reads. */
static void build_picture(struct player_painter *painter)
{
	const WGPUTexture texture = wgpuDeviceCreateTexture(
		painter->device->device,
		&(WGPUTextureDescriptor){
			.label = neu_webgpu_text("picture"),
			.usage = WGPUTextureUsage_StorageBinding |
				 WGPUTextureUsage_TextureBinding,
			.dimension = WGPUTextureDimension_2D,
			.size = { NEU_OUTPUT_WIDTH, NEU_OUTPUT_HEIGHT, 1 },
			.format = WGPUTextureFormat_RGBA8Unorm,
			.mipLevelCount = 1,
			.sampleCount = 1 });
	const WGPUTextureView view = wgpuTextureCreateView(texture, NULL);
	const WGPUBindGroupEntry entry = { .binding = 0, .textureView = view };
	const WGPUBindGroupLayout layout =
		wgpuRenderPipelineGetBindGroupLayout(painter->triangle, 0);

	painter->picture = bind(painter, NEU_WGSL_TEXTURES, &entry, 1);
	painter->copied = wgpuDeviceCreateBindGroup(
		painter->device->device,
		&(WGPUBindGroupDescriptor){
			.layout = layout, .entryCount = 1, .entries = &entry });
	wgpuBindGroupLayoutRelease(layout);
	wgpuTextureViewRelease(view);
	wgpuTextureRelease(texture);
}

static WGPUBindGroup bind_input(struct player_painter *painter, WGPUBuffer rgb,
				const struct neu_preview *preview)
{
	const WGPUBuffer inset = preview ? preview->rgb : rgb;
	struct player_painter_input *input = &painter->inputs[preview != NULL];
	const WGPUBindGroupEntry entries[] = {
		{ .binding = 0, .buffer = rgb, .size = WGPU_WHOLE_SIZE },
		{ .binding = 2, .buffer = inset, .size = WGPU_WHOLE_SIZE },
	};

	if (input->rgb == rgb && input->inset == inset)
		return input->group;
	/* The group keeps its buffers, so no other can have their address. */
	if (input->group)
		wgpuBindGroupRelease(input->group);
	*input = (struct player_painter_input){
		.rgb = rgb,
		.inset = inset,
		.group = bind(painter, NEU_WGSL_BUFFERS, entries,
			      ARRAY_SIZE(entries)),
	};
	return input->group;
}

static void release_groups(WGPUBindGroup *groups, size_t nr)
{
	size_t i;

	for (i = 0; i < nr; i++)
		if (groups[i])
			wgpuBindGroupRelease(groups[i]);
}

/* The frame as a picture, scaled to the size of the drawable. */
static void encode_picture(struct player_painter *painter,
			   WGPUCommandEncoder commands,
			   const struct player_painting *frame)
{
	const u16 *workgroup = painter->entry->workgroup;
	const WGPUBindGroup options =
		painter->options[frame->menu][frame->preview != NULL];
	const WGPUComputePassEncoder pass =
		wgpuCommandEncoderBeginComputePass(commands, NULL);

	wgpuComputePassEncoderSetPipeline(pass, painter->kernel);
	wgpuComputePassEncoderSetBindGroup(pass, NEU_WGSL_TEXTURES,
					   painter->picture, 0, NULL);
	wgpuComputePassEncoderSetBindGroup(
		pass, NEU_WGSL_BUFFERS,
		bind_input(painter, frame->rgb, frame->preview), 0, NULL);
	wgpuComputePassEncoderSetBindGroup(pass, NEU_WGSL_UNIFORMS, options, 0,
					   NULL);
	wgpuComputePassEncoderDispatchWorkgroups(
		pass, DIV_ROUND_UP(NEU_OUTPUT_WIDTH, workgroup[0]),
		DIV_ROUND_UP(NEU_OUTPUT_HEIGHT, workgroup[1]), 1);
	wgpuComputePassEncoderEnd(pass);
	wgpuComputePassEncoderRelease(pass);
}

static void encode_copy(const struct player_painter *painter,
			WGPUCommandEncoder commands, WGPUTexture target)
{
	const WGPUTextureView view = wgpuTextureCreateView(target, NULL);
	const WGPURenderPassColorAttachment color = {
		.view = view,
		.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
		.loadOp = WGPULoadOp_Clear,
		.storeOp = WGPUStoreOp_Store,
	};
	const WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(
		commands,
		&(WGPURenderPassDescriptor){ .colorAttachmentCount = 1,
					     .colorAttachments = &color });

	wgpuRenderPassEncoderSetPipeline(pass, painter->triangle);
	wgpuRenderPassEncoderSetBindGroup(pass, 0, painter->copied, 0, NULL);
	wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
	wgpuRenderPassEncoderEnd(pass);
	wgpuRenderPassEncoderRelease(pass);
	wgpuTextureViewRelease(view);
}

void player_painter_create(struct player_painter *painter,
			   struct neu_webgpu_device *device, WGPUBuffer rgb)
{
	*painter = (struct player_painter){ .device = device };
	build_kernel(painter);
	build_options(painter);
	build_triangle(painter);
	build_picture(painter);
	bind_input(painter, rgb, NULL);
}

void player_painter_destroy(struct player_painter *painter)
{
	release_groups(&painter->picture, 1);
	release_groups(&painter->copied, 1);
	release_groups(&painter->inputs[0].group, 1);
	release_groups(&painter->inputs[1].group, 1);
	release_groups(&painter->options[0][0], 4);
	if (painter->triangle)
		wgpuRenderPipelineRelease(painter->triangle);
	if (painter->kernel)
		wgpuComputePipelineRelease(painter->kernel);
	*painter = (struct player_painter){};
}

WGPUCommandBuffer player_painter_paint(struct player_painter *painter,
				       const struct player_painting *frame,
				       WGPUTexture target)
{
	const WGPUCommandEncoder encoder =
		wgpuDeviceCreateCommandEncoder(painter->device->device, NULL);
	WGPUCommandBuffer commands;

	BUG_ON(wgpuBufferGetSize(frame->rgb) < FRAME_BYTES);
	DEBUG_BUG_ON(frame->preview &&
		     wgpuBufferGetSize(frame->preview->rgb) < PREVIEW_BYTES);
	encode_picture(painter, encoder, frame);
	encode_copy(painter, encoder, target);
	commands = wgpuCommandEncoderFinish(encoder, NULL);
	wgpuCommandEncoderRelease(encoder);
	return commands;
}
