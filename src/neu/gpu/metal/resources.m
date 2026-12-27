/* What a session loads: textures, pipelines and passes, as Metal wants them. */
#include "neu/gpu/gpu.h"

static_assert(NEU_USE_SAMPLE == MTLTextureUsageShaderRead &&
		      NEU_USE_WRITE == MTLTextureUsageShaderWrite &&
		      NEU_USE_TARGET == MTLTextureUsageRenderTarget,
	      "the uses are Metal's own bits");

/* clang-format off */
#define ASTC(w, h)                                                \
	[NEU_FORMAT_ASTC_##w##X##h] =                             \
		{ MTLPixelFormatASTC_##w##x##h##_LDR, w, h, 16 }, \
	[NEU_FORMAT_ASTC_##w##X##h##_SRGB] =                      \
		{ MTLPixelFormatASTC_##w##x##h##_sRGB, w, h, 16 }
/* clang-format on */

static const struct {
	MTLPixelFormat pixel;
	/* Texels of a block across and down, and its bytes. */
	u8 width;
	u8 height;
	u8 bytes;
} formats[NEU_FORMATS] = {
	[NEU_FORMAT_RGBA8] = { MTLPixelFormatRGBA8Unorm, 1, 1, 4 },
	[NEU_FORMAT_RGBA8_SRGB] = { MTLPixelFormatRGBA8Unorm_sRGB, 1, 1, 4 },
	[NEU_FORMAT_RG8] = { MTLPixelFormatRG8Unorm, 1, 1, 2 },
	[NEU_FORMAT_R16F] = { MTLPixelFormatR16Float, 1, 1, 2 },
	[NEU_FORMAT_RGBA16F] = { MTLPixelFormatRGBA16Float, 1, 1, 8 },
	[NEU_FORMAT_DEPTH32F] = { MTLPixelFormatDepth32Float, 1, 1, 4 },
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

int neu_buffer_create(neu_buffer_t *out, const struct neu_gpu *gpu, size_t n,
		      struct neu_err *err)
{
	*out = [gpu->device
		newBufferWithLength:n
			    options:MTLResourceStorageModePrivate |
				    MTLResourceHazardTrackingModeUntracked];
	if (!*out)
		return neu_fail(err, -EIO,
				"Metal allocation failed for %zu bytes", n);
	return 0;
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

int neu_texture_create(neu_texture_t *out, const struct neu_gpu *gpu,
		       const struct neu_texture_desc *desc, struct neu_err *err)
{
	static const MTLTextureType types[] = {
		[NEU_SHAPE_2D] = MTLTextureType2D,
		[NEU_SHAPE_ARRAY] = MTLTextureType2DArray,
		[NEU_SHAPE_3D] = MTLTextureType3D,
		[NEU_SHAPE_CUBE] = MTLTextureTypeCube,
	};
	MTLTextureDescriptor *t __free(objc) =
		[[MTLTextureDescriptor alloc] init];

	t.textureType = types[desc->shape];
	t.pixelFormat = formats[desc->format].pixel;
	t.width = desc->width;
	t.height = desc->height;
	if (desc->shape == NEU_SHAPE_3D)
		t.depth = desc->depth;
	else if (desc->shape == NEU_SHAPE_ARRAY)
		t.arrayLength = desc->depth;
	t.mipmapLevelCount = desc->levels ? desc->levels : whole_chain(desc);
	t.storageMode = MTLStorageModePrivate;
	/*
	 * Metal reads RGBA8 as sRGB without being told. To say that the pixel
	 * format changes would turn off the texture's compression.
	 */
	t.usage = desc->use & ~NEU_USE_SRGB_VIEW;
	if (desc->samples > 1) {
		t.textureType = MTLTextureType2DMultisample;
		t.sampleCount = desc->samples;
		if (gpu->device.hasUnifiedMemory &&
		    !(desc->use & NEU_USE_SAMPLE))
			t.storageMode = MTLStorageModeMemoryless;
	}
	*out = [gpu->device newTextureWithDescriptor:t];
	if (!*out)
		return neu_fail(err, -EIO, "%s allocation failed", desc->what);
	return 0;
}

int neu_texture_srgb(neu_texture_t *out, neu_texture_t texture,
		     struct neu_err *err)
{
	*out = [texture
		newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB];
	if (!*out)
		return neu_fail(err, -EIO, "No sRGB view of a texture");
	return 0;
}

int neu_texture_fill(neu_texture_t texture, const struct neu_gpu *gpu,
		     neu_blit_t blit, const struct neu_texture_desc *desc,
		     u32 levels, struct neu_bytes data, struct neu_err *err)
{
	const u32 layers = desc->shape == NEU_SHAPE_ARRAY ? desc->depth : 1;
	const u32 across = formats[desc->format].width;
	const u32 down = formats[desc->format].height;
	size_t row, bytes;
	size_t at = 0;
	u32 width, height;
	u32 level, layer;

	/* The command buffer retains it until the blit completes. */
	id<MTLBuffer> staging __free(objc) = [gpu->device
		newBufferWithBytes:data.data
			    length:data.len
			   options:MTLResourceStorageModeShared];
	if (!staging)
		return neu_fail(err, -EIO, "%s allocation failed", desc->what);
	for (level = 0; level < levels; level++) {
		width = max(desc->width >> level, 1U);
		height = max(desc->height >> level, 1U);
		row = (size_t)DIV_ROUND_UP(width, across) *
		      formats[desc->format].bytes;
		bytes = row * DIV_ROUND_UP(height, down);
		for (layer = 0; layer < layers; layer++, at += bytes) {
			BUG_ON(at + bytes > data.len);
			[blit copyFromBuffer:staging
				       sourceOffset:at
				  sourceBytesPerRow:row
				sourceBytesPerImage:bytes
					 sourceSize:MTLSizeMake(width, height,
								1)
					  toTexture:texture
				   destinationSlice:layer
				   destinationLevel:level
				  destinationOrigin:MTLOriginMake(0, 0, 0)];
		}
	}
	BUG_ON(at != data.len);
	return 0;
}

int neu_depth_create(neu_depth_t *out, const struct neu_gpu *gpu,
		     enum neu_depth_mode mode, struct neu_err *err)
{
	MTLDepthStencilDescriptor *desc __free(objc) =
		[[MTLDepthStencilDescriptor alloc] init];

	desc.depthCompareFunction = mode == NEU_DEPTH_EQUAL ?
					    MTLCompareFunctionEqual :
					    MTLCompareFunctionLess;
	desc.depthWriteEnabled = mode == NEU_DEPTH_WRITE;
	*out = [gpu->device newDepthStencilStateWithDescriptor:desc];
	if (!*out)
		return neu_fail(err, -EIO, "No depth state");
	return 0;
}

int neu_pipeline_create(neu_pipeline_t *out, const struct neu_gpu *gpu,
			const struct neu_pipeline_desc *desc,
			struct neu_err *err)
{
	MTLRenderPipelineDescriptor *p __free(objc) =
		[[MTLRenderPipelineDescriptor alloc] init];
	/* Every Metal render pipeline has attachment slot 0. */
	MTLRenderPipelineColorAttachmentDescriptor *color =
		p.colorAttachments[0];
	id<MTLFunction> vertex __free(objc) =
		[gpu->library newFunctionWithName:@(desc->vertex)];
	id<MTLFunction> fragment __free(objc) =
		desc->fragment ?
			[gpu->library newFunctionWithName:@(desc->fragment)] :
			nil;
	NSError *error = nil;

	*out = nil;
	if (!vertex)
		return neu_fail(err, -EIO, "Missing %s shader", desc->vertex);
	if (desc->fragment && !fragment)
		return neu_fail(err, -EIO, "Missing %s shader", desc->fragment);
	p.vertexFunction = vertex;
	p.fragmentFunction = fragment;
	p.rasterSampleCount = max_t(u8, desc->samples, 1);
	p.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
	if (fragment)
		color.pixelFormat = MTLPixelFormatRGBA16Float;
	if (desc->blend == NEU_BLEND_OVER) {
		color.blendingEnabled = YES;
		color.destinationRGBBlendFactor =
			MTLBlendFactorOneMinusSourceAlpha;
		color.destinationAlphaBlendFactor =
			MTLBlendFactorOneMinusSourceAlpha;
	} else if (desc->blend == NEU_BLEND_NO_COLOR) {
		color.writeMask = MTLColorWriteMaskNone;
	}
	*out = [gpu->device newRenderPipelineStateWithDescriptor:p
							   error:&error];
	if (!*out)
		return neu_fail(err, -EIO, "Metal pipeline %s: %s",
				desc->vertex, neu_objc_describe(error));
	return 0;
}

int neu_target_create(neu_target_t *out, const struct neu_gpu *gpu,
		      const struct neu_target_desc *desc, struct neu_err *err)
{
	MTLRenderPassDescriptor *pass = [[MTLRenderPassDescriptor alloc] init];
	MTLRenderPassColorAttachmentDescriptor *color =
		pass.colorAttachments[0];
	MTLRenderPassDepthAttachmentDescriptor *depth = pass.depthAttachment;

	/* Only other backends make it on a device. */
	(void)gpu;
	*out = pass;
	if (!pass)
		return neu_fail(err, -EIO, "No render pass");
	if (desc->color) {
		color.texture = desc->color;
		color.loadAction = MTLLoadActionClear;
		color.clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
		color.storeAction = MTLStoreActionStore;
	}
	if (desc->resolve) {
		color.resolveTexture = desc->resolve;
		color.storeAction = MTLStoreActionMultisampleResolve;
	}
	depth.texture = desc->depth;
	depth.loadAction = MTLLoadActionClear;
	depth.clearDepth = 1.0;
	depth.storeAction = desc->keep_depth ? MTLStoreActionStore :
					       MTLStoreActionDontCare;
	return 0;
}

int neu_fence_create(neu_fence_t *out, const struct neu_gpu *gpu,
		     struct neu_err *err)
{
	*out = [gpu->device newFence];
	if (!*out)
		return neu_fail(err, -EIO, "No fence");
	return 0;
}

void neu_scaler_create(neu_scaler_t *out, u8 use[2], const struct neu_gpu *gpu,
		       struct neu_extent size, bool hdr)
{
	MTLFXSpatialScalerDescriptor *desc __free(objc) = nil;

	*out = nil;
	use[0] = 0;
	use[1] = 0;
	if (![MTLFXSpatialScalerDescriptor supportsDevice:gpu->device])
		return;
	desc = [[MTLFXSpatialScalerDescriptor alloc] init];
	desc.inputWidth = size.width;
	desc.inputHeight = size.height;
	desc.outputWidth = NEU_OUTPUT_WIDTH;
	desc.outputHeight = NEU_OUTPUT_HEIGHT;
	desc.colorTextureFormat = MTLPixelFormatRGBA16Float;
	desc.outputTextureFormat = MTLPixelFormatRGBA16Float;
	desc.colorProcessingMode =
		hdr ? MTLFXSpatialScalerColorProcessingModeHDR :
		      MTLFXSpatialScalerColorProcessingModePerceptual;
	*out = [desc newSpatialScalerWithDevice:gpu->device];
	if (!*out)
		return;
	use[0] = (u8)(*out).colorTextureUsage;
	use[1] = (u8)(*out).outputTextureUsage;
}
