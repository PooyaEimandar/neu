/* The smaller levels of a texture, for which WebGPU has no command. */
#include "neu/gpu/webgpu/device.h"

#include "neu/base/embed.h"

NEU_EMBED(neu_embed_mips_wgsl);

/* The threads of a group across and down. */
enum { SIDE = 8 };

/* How each way is called in mips.wgsl, and where it writes. */
static const struct {
	const char *name;
	u32 binding;
} ways[NEU_MIPS] = {
	[NEU_MIP_HALF] = { "mean_halves", 2 },
	[NEU_MIP_UNORM] = { "mean_bytes", 3 },
	[NEU_MIP_SRGB] = { "mean_light", 3 },
};

static enum neu_webgpu_mip way_of(neu_texture_t texture)
{
	if (texture->srgb)
		return NEU_MIP_SRGB;
	if (wgpuTextureGetFormat(texture->texture) ==
	    WGPUTextureFormat_RGBA16Float)
		return NEU_MIP_HALF;
	return NEU_MIP_UNORM;
}

static WGPUComputePipeline get_pipeline(struct neu_webgpu_device *device,
					enum neu_webgpu_mip way)
{
	const char *name = ways[way].name;
	WGPUShaderModule module;

	if (!device->linear)
		device->linear = wgpuDeviceCreateSampler(
			device->device,
			&(WGPUSamplerDescriptor){
				.magFilter = WGPUFilterMode_Linear,
				.minFilter = WGPUFilterMode_Linear,
				.maxAnisotropy = 1 });
	if (device->mips[way])
		return device->mips[way];
	module = neu_webgpu_module(device, "mips",
				   NEU_EMBED_BYTES(neu_embed_mips_wgsl));
	device->mips[way] = wgpuDeviceCreateComputePipeline(
		device->device,
		&(WGPUComputePipelineDescriptor){
			.label = neu_webgpu_text(name),
			.compute = { .module = module,
				     .entryPoint = neu_webgpu_text(name) } });
	wgpuShaderModuleRelease(module);
	return device->mips[way];
}

static WGPUTextureView level_view(neu_texture_t texture, u32 level,
				  WGPUTextureUsage usage)
{
	const bool decode = texture->srgb &&
			    usage == WGPUTextureUsage_TextureBinding;

	return wgpuTextureCreateView(
		texture->texture,
		&(WGPUTextureViewDescriptor){
			.format = decode ? WGPUTextureFormat_RGBA8UnormSrgb :
					   WGPUTextureFormat_Undefined,
			.dimension = WGPUTextureViewDimension_2DArray,
			.baseMipLevel = level,
			.mipLevelCount = 1,
			.arrayLayerCount = WGPU_ARRAY_LAYER_COUNT_UNDEFINED,
			.usage = usage });
}

/* What makes each level but the largest, for as long as the texture lives. */
static void build_groups(neu_texture_t texture,
			 const struct neu_webgpu_device *device,
			 WGPUComputePipeline pipeline, u32 binding)
{
	const WGPUBindGroupLayout layout =
		wgpuComputePipelineGetBindGroupLayout(pipeline, 0);
	WGPUBindGroupEntry entries[] = {
		{ .binding = 0 },
		{ .binding = 1, .sampler = device->linear },
		{ .binding = binding },
	};
	const WGPUBindGroupDescriptor desc = {
		.label = neu_webgpu_text("mips"),
		.layout = layout,
		.entryCount = ARRAY_SIZE(entries),
		.entries = entries,
	};
	u32 i;

	texture->mips =
		neu_zalloc_array(texture->levels, sizeof(*texture->mips));
	for (i = 1; i < texture->levels; i++) {
		entries[0].textureView = level_view(
			texture, i - 1, WGPUTextureUsage_TextureBinding);
		entries[2].textureView =
			level_view(texture, i, WGPUTextureUsage_StorageBinding);
		texture->mips[i] =
			wgpuDeviceCreateBindGroup(device->device, &desc);
		wgpuTextureViewRelease(entries[0].textureView);
		wgpuTextureViewRelease(entries[2].textureView);
	}
	wgpuBindGroupLayoutRelease(layout);
}

void neu_webgpu_mips(struct neu_webgpu_list *list, neu_texture_t texture)
{
	struct neu_webgpu_device *device = list->session->device;
	const enum neu_webgpu_mip way = way_of(texture);
	const WGPUComputePipeline pipeline = get_pipeline(device, way);
	WGPUComputePassEncoder pass;
	u32 i;

	BUG_ON(texture->dimension == WGPUTextureViewDimension_3D);
	if (!texture->mips)
		build_groups(texture, device, pipeline, ways[way].binding);
	pass = neu_webgpu_begin_compute(list, false)->pass;
	wgpuComputePassEncoderSetPipeline(pass, pipeline);
	for (i = 1; i < texture->levels; i++) {
		wgpuComputePassEncoderSetBindGroup(pass, 0, texture->mips[i], 0,
						   NULL);
		wgpuComputePassEncoderDispatchWorkgroups(
			pass, DIV_ROUND_UP(max(texture->width >> i, 1U), SIDE),
			DIV_ROUND_UP(max(texture->height >> i, 1U), SIDE),
			texture->depth);
	}
	neu_webgpu_end_compute(&list->compute);
}
