/*
 * What a frame calls of neu/gpu/gpu.h, on Metal: the same messages, with the
 * same arguments, as if they were written out. Only Objective-C can send them,
 * so a file of plain C that calls one does not compile.
 */
#ifndef NEU_GPU_METAL_ENCODE_H
#define NEU_GPU_METAL_ENCODE_H

#if defined(__OBJC__)

static __always_inline void neu_cmd_commit(neu_cmd_t cmd)
{
	[cmd commit];
}

static __always_inline neu_queue_t neu_cmd_queue(neu_cmd_t cmd)
{
	return cmd.commandQueue;
}

static __always_inline int neu_cmd_drain(double span[2], neu_cmd_t first,
					 const neu_cmd_t *last,
					 struct neu_err *err)
{
	const int ret = neu_gpu_wait(NULL, *last, err);

	if (ret)
		return ret;
	span[0] = first.GPUStartTime;
	span[1] = (*last).GPUEndTime;
	return 0;
}

static __always_inline const char *neu_cmd_failure(neu_cmd_t cmd)
{
	NSError *error = cmd.error;

	return error ? neu_objc_describe(error) : NULL;
}

static __always_inline double neu_cmd_seconds(neu_cmd_t cmd)
{
	return cmd.GPUEndTime - cmd.GPUStartTime;
}

static __always_inline neu_compute_t neu_compute_begin(neu_cmd_t cmd)
{
	return [cmd computeCommandEncoder];
}

static __always_inline neu_compute_t neu_compute_begin_parallel(neu_cmd_t cmd)
{
	return [cmd
		computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}

static __always_inline void neu_compute_texture(neu_compute_t enc, u32 slot,
						neu_texture_t texture)
{
	[enc setTexture:texture atIndex:slot];
}

static __always_inline void neu_compute_textures(neu_compute_t enc, u32 first,
						 const neu_texture_t *textures,
						 size_t nr)
{
	[enc setTextures:textures withRange:NSMakeRange(first, nr)];
}

static __always_inline void neu_compute_buffer(neu_compute_t enc, u32 slot,
					       neu_buffer_t buffer, size_t at)
{
	DEBUG_BUG_ON(!IS_MULTIPLE(at, NEU_OFFSET_STEP));
	[enc setBuffer:buffer offset:at atIndex:slot];
}

static __always_inline void neu_compute_bytes(neu_compute_t enc, u32 slot,
					      const void *data, size_t len)
{
	[enc setBytes:data length:len atIndex:slot];
}

static __always_inline void neu_compute_signal(neu_compute_t enc,
					       neu_fence_t fence)
{
	[enc updateFence:fence];
}

static __always_inline void neu_compute_end(neu_compute_t enc)
{
	[enc endEncoding];
}

static __always_inline neu_draw_t neu_draw_begin(neu_cmd_t cmd,
						 neu_target_t target)
{
	return [cmd renderCommandEncoderWithDescriptor:target];
}

static __always_inline void neu_draw_wait(neu_draw_t draw, neu_fence_t fence)
{
	[draw waitForFence:fence beforeStages:MTLRenderStageVertex];
}

static __always_inline void neu_draw_pipeline(neu_draw_t draw,
					      neu_pipeline_t pipeline)
{
	[draw setRenderPipelineState:pipeline];
}

static __always_inline void neu_draw_depth(neu_draw_t draw, neu_depth_t depth)
{
	[draw setDepthStencilState:depth];
}

/*
 * Metal's own struct goes from where it is made into the message. Through an
 * inline function the compiler would work out all six members before it stores
 * the first.
 */
typedef MTLViewport neu_viewport_t;

#define neu_draw_viewport(draw, ...) [(draw) setViewport:__VA_ARGS__]

static __always_inline void neu_draw_scissor(neu_draw_t draw, size_t x,
					     size_t y, size_t width,
					     size_t height)
{
	[draw setScissorRect:(MTLScissorRect){ x, y, width, height }];
}

static __always_inline void neu_vertex_buffer(neu_draw_t draw, u32 slot,
					      neu_buffer_t buffer, size_t at)
{
	DEBUG_BUG_ON(!IS_MULTIPLE(at, NEU_OFFSET_STEP));
	[draw setVertexBuffer:buffer offset:at atIndex:slot];
}

static __always_inline void neu_vertex_bytes(neu_draw_t draw, u32 slot,
					     const void *data, size_t len)
{
	[draw setVertexBytes:data length:len atIndex:slot];
}

static __always_inline void neu_fragment_buffer(neu_draw_t draw, u32 slot,
						neu_buffer_t buffer, size_t at)
{
	DEBUG_BUG_ON(!IS_MULTIPLE(at, NEU_OFFSET_STEP));
	[draw setFragmentBuffer:buffer offset:at atIndex:slot];
}

static __always_inline void neu_fragment_bytes(neu_draw_t draw, u32 slot,
					       const void *data, size_t len)
{
	[draw setFragmentBytes:data length:len atIndex:slot];
}

static __always_inline void neu_fragment_textures(neu_draw_t draw, u32 first,
						  const neu_texture_t *textures,
						  size_t nr)
{
	[draw setFragmentTextures:textures withRange:NSMakeRange(first, nr)];
}

static __always_inline void neu_draw_triangles(neu_draw_t draw, size_t first,
					       size_t nr)
{
	[draw drawPrimitives:MTLPrimitiveTypeTriangle
		 vertexStart:first
		 vertexCount:nr];
}

static __always_inline void neu_draw_instances(neu_draw_t draw, size_t first,
					       size_t nr, size_t instances)
{
	[draw drawPrimitives:MTLPrimitiveTypeTriangle
		  vertexStart:first
		  vertexCount:nr
		instanceCount:instances];
}

static __always_inline void
neu_draw_indexed(neu_draw_t draw, neu_buffer_t indices, size_t first, size_t nr)
{
	[draw drawIndexedPrimitives:MTLPrimitiveTypeTriangle
			 indexCount:nr
			  indexType:MTLIndexTypeUInt32
			indexBuffer:indices
		  indexBufferOffset:first * sizeof(u32)];
}

static __always_inline void neu_draw_end(neu_draw_t draw)
{
	[draw endEncoding];
}

static __always_inline neu_blit_t neu_blit_begin(neu_cmd_t cmd)
{
	return [cmd blitCommandEncoder];
}

static __always_inline void neu_blit_mips(neu_blit_t blit,
					  neu_texture_t texture)
{
	[blit generateMipmapsForTexture:texture];
}

static __always_inline void neu_blit_end(neu_blit_t blit)
{
	[blit endEncoding];
}

/*
 * MetalFX keeps its arguments in properties, one message each. A single call
 * for all of them would read every argument before the first message and hold
 * it across the others.
 */
static __always_inline void neu_scaler_input(neu_scaler_t scaler,
					     neu_texture_t from,
					     const struct neu_extent *size)
{
	scaler.colorTexture = from;
	scaler.inputContentWidth = size->width;
	scaler.inputContentHeight = size->height;
}

static __always_inline void neu_scaler_output(neu_scaler_t scaler,
					      neu_texture_t to)
{
	scaler.outputTexture = to;
}

static __always_inline void neu_scaler_encode(neu_scaler_t scaler,
					      neu_cmd_t cmd)
{
	[scaler encodeToCommandBuffer:cmd];
}

static __always_inline size_t neu_texture_height(neu_texture_t texture)
{
	return texture.height;
}

static __always_inline void neu_buffer_release(neu_buffer_t buffer)
{
	[buffer release];
}

static __always_inline void neu_texture_release(neu_texture_t texture)
{
	[texture release];
}

static __always_inline void neu_depth_release(neu_depth_t depth)
{
	[depth release];
}

static __always_inline void neu_pipeline_release(neu_pipeline_t pipeline)
{
	[pipeline release];
}

static __always_inline void neu_target_release(neu_target_t target)
{
	[target release];
}

static __always_inline void neu_fence_release(neu_fence_t fence)
{
	[fence release];
}

static __always_inline void neu_scaler_release(neu_scaler_t scaler)
{
	[scaler release];
}

/* __free(neu_texture) releases the variable's texture when its scope ends. */
DEFINE_FREE(neu_texture, neu_texture_t, neu_texture_release(_T))

#endif

#endif /* NEU_GPU_METAL_ENCODE_H */
