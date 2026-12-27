#include "metal_lane.h"

#include "neu/base/mem.h"

static int finish(double *us, mtl_commands_t cmd, struct neu_err *err)
{
	[cmd commit];
	[cmd waitUntilCompleted];
	if (cmd.error)
		return neu_fail(err, -EIO, "Metal: %s",
				neu_objc_describe(cmd.error));
	if (us)
		*us = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6;
	return 0;
}

/* Copy every level and layer between a texture and the bytes of a job. */
static void copy_image(mtl_blit_encoder_t blit, const struct job_image *image,
		       mtl_texture_t texture, mtl_buffer_t bytes, bool up)
{
	const MTLOrigin origin = {};
	struct job_level l;
	MTLSize size;
	size_t at = 0;
	u32 level;
	u32 slice;

	for (level = 0; level < image->levels; level++) {
		l = job_level(image, level, image->format);
		size = MTLSizeMake(l.width, l.height, l.depth);
		for (slice = 0; slice < image->layers; slice++) {
			if (up)
				[blit copyFromBuffer:bytes
					       sourceOffset:at
					  sourceBytesPerRow:l.row
					sourceBytesPerImage:l.row * l.rows
						 sourceSize:size
						  toTexture:texture
					   destinationSlice:slice
					   destinationLevel:level
					  destinationOrigin:origin];
			else
				[blit copyFromTexture:texture
						     sourceSlice:slice
						     sourceLevel:level
						    sourceOrigin:origin
						      sourceSize:size
							toBuffer:bytes
					       destinationOffset:at
					  destinationBytesPerRow:l.row
					destinationBytesPerImage:l.row *
								 l.rows];
			at += l.layer;
		}
	}
}

int metal_read_texture(u8 *to, const struct job_image *image,
		       mtl_texture_t texture, mtl_queue_t queue,
		       struct neu_err *err)
{
	const size_t size = job_image_size(image, image->format);
	mtl_buffer_t bytes __free(objc) = [queue.device
		newBufferWithLength:size
			    options:MTLResourceStorageModeShared];
	const mtl_commands_t cmd = [queue commandBuffer];
	const mtl_blit_encoder_t blit = [cmd blitCommandEncoder];
	int ret;

	copy_image(blit, image, texture, bytes, false);
	[blit endEncoding];
	ret = finish(NULL, cmd, err);
	if (!ret)
		memcpy(to, bytes.contents, size);
	return ret;
}

static MTLTextureDescriptor *describe(const struct job_image *image)
{
	MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];

	desc.textureType = image->shape;
	desc.pixelFormat = image->format->metal;
	desc.width = image->width;
	desc.height = image->height;
	desc.depth = image->depth;
	desc.arrayLength =
		image->shape == MTLTextureType2DArray ? image->layers : 1;
	desc.mipmapLevelCount = image->levels;
	desc.usage = image->usage;
	desc.storageMode = MTLStorageModePrivate;
	return [desc autorelease];
}

static int fill_image(mtl_texture_t texture, const struct job_image *image,
		      mtl_queue_t queue, struct neu_err *err)
{
	mtl_buffer_t bytes __free(objc) = [queue.device
		newBufferWithBytes:image->data
			    length:image->size
			   options:MTLResourceStorageModeShared];
	const mtl_commands_t cmd = [queue commandBuffer];
	const mtl_blit_encoder_t blit = [cmd blitCommandEncoder];

	copy_image(blit, image, texture, bytes, true);
	[blit endEncoding];
	return finish(NULL, cmd, err);
}

static int make_resources(struct metal_lane *lane, struct neu_err *err)
{
	const struct job *job = lane->job;
	const mtl_device_t device = lane->queue.device;
	size_t i;
	int ret;

	for (i = 0; i < job->nr_memories; i++) {
		lane->buffers[i] = [device
			newBufferWithBytes:job->memories[i].data
				    length:job->memories[i].size
				   options:MTLResourceStorageModeShared];
		if (!lane->buffers[i])
			return neu_fail(err, -EIO, "No Metal buffer");
	}
	for (i = 0; i < job->nr_images; i++) {
		lane->textures[i] = [device
			newTextureWithDescriptor:describe(&job->images[i])];
		if (!lane->textures[i])
			return neu_fail(err, -EIO, "No Metal texture");
		ret = fill_image(lane->textures[i], &job->images[i],
				 lane->queue, err);
		if (ret)
			return ret;
	}
	return 0;
}

/* The programs */

static id<MTLFunction> function(mtl_library_t library, const char *name)
{
	return *name ? [[library newFunctionWithName:@(name)] autorelease] :
		       nil;
}

static int make_program(id *out, const struct job_program *program,
			mtl_library_t library, struct neu_err *err)
{
	const mtl_device_t device = library.device;
	MTLRenderPipelineDescriptor *desc;
	NSError *error = nil;

	if (!library) {
		*out = [(program->compute ?: (id)program->render) retain];
		return 0;
	}
	if (program->descriptor) {
		desc = [[program->descriptor copy] autorelease];
		desc.vertexFunction = function(library, program->names[0]);
		desc.fragmentFunction = function(library, program->names[1]);
		*out = [device newRenderPipelineStateWithDescriptor:desc
							      error:&error];
	} else {
		*out = [device newComputePipelineStateWithFunction:
				       function(library, program->names[0])
							     error:&error];
	}
	if (!*out)
		return neu_fail(err, -EIO, "Metal pipeline %s: %s",
				program->names[0], neu_objc_describe(error));
	return 0;
}

static int make_programs(struct metal_lane *lane, mtl_library_t library,
			 struct neu_err *err)
{
	const struct job *job = lane->job;
	size_t i, k;
	int ret;

	if (job->kernel)
		return make_program(&lane->programs[0], job->kernel, library,
				    err);
	for (i = 0; i < job->nr_draws; i++) {
		for (k = 0; k < i; k++)
			if (job->draws[k].program == job->draws[i].program)
				break;
		if (k < i) {
			lane->programs[i] = [lane->programs[k] retain];
			continue;
		}
		ret = make_program(&lane->programs[i], job->draws[i].program,
				   library, err);
		if (ret)
			return ret;
	}
	return 0;
}

/* A target that lives only as long as the pass, as the engine has them. */
static mtl_texture_t make_target(const struct metal_lane *lane,
				 MTLPixelFormat format)
{
	const struct job_target *target = &lane->job->target;
	MTLTextureDescriptor *desc = [MTLTextureDescriptor
		texture2DDescriptorWithPixelFormat:format
					     width:target->width
					    height:target->height
					 mipmapped:NO];

	if (target->samples > 1) {
		desc.textureType = MTLTextureType2DMultisample;
		desc.sampleCount = target->samples;
	}
	desc.storageMode = MTLStorageModeMemoryless;
	desc.usage = MTLTextureUsageRenderTarget;
	return [lane->queue.device newTextureWithDescriptor:desc];
}

static void make_pass(struct metal_lane *lane)
{
	const struct job_target *target = &lane->job->target;
	MTLRenderPassColorAttachmentDescriptor *color;
	MTLRenderPassDepthAttachmentDescriptor *z;
	mtl_texture_t image;

	lane->pass = [[MTLRenderPassDescriptor alloc] init];
	color = lane->pass.colorAttachments[0];
	z = lane->pass.depthAttachment;
	if (target->color != JOB_NONE) {
		image = lane->textures[target->color];
		color.loadAction = MTLLoadActionClear;
		color.clearColor = target->clear;
		if (target->samples > 1) {
			lane->samples = make_target(lane, image.pixelFormat);
			color.texture = lane->samples;
			color.resolveTexture = image;
			color.storeAction = MTLStoreActionMultisampleResolve;
		} else {
			color.texture = image;
			color.storeAction = MTLStoreActionStore;
		}
	}
	if (!target->has_depth)
		return;
	z.loadAction = MTLLoadActionClear;
	z.clearDepth = target->clear_depth;
	if (target->depth != JOB_NONE) {
		z.texture = lane->textures[target->depth];
		z.storeAction = MTLStoreActionStore;
	} else {
		lane->depth = make_target(lane, target->depth_format);
		z.texture = lane->depth;
		z.storeAction = MTLStoreActionDontCare;
	}
}

int metal_lane_open(struct metal_lane *lane, const struct job *job,
		    mtl_queue_t queue, mtl_library_t library,
		    struct neu_err *err)
{
	int ret;

	*lane = (struct metal_lane){
		.job = job,
		.queue = [queue retain],
		.buffers = neu_zalloc_array(job->nr_memories + 1,
					    sizeof(*lane->buffers)),
		.textures = neu_zalloc_array(job->nr_images + 1,
					     sizeof(*lane->textures)),
		.programs = neu_zalloc_array(job->nr_draws + 1,
					     sizeof(*lane->programs)),
	};
	ret = make_resources(lane, err);
	if (!ret)
		ret = make_programs(lane, library, err);
	if (!ret && !job->kernel)
		make_pass(lane);
	if (ret)
		metal_lane_close(lane);
	return ret;
}

void metal_lane_close(struct metal_lane *lane)
{
	const struct job *job = lane->job;
	size_t i;

	for (i = 0; lane->buffers && i < job->nr_memories; i++)
		[lane->buffers[i] release];
	for (i = 0; lane->textures && i < job->nr_images; i++)
		[lane->textures[i] release];
	for (i = 0; lane->programs && i < job->nr_draws + 1; i++)
		[lane->programs[i] release];
	free(lane->buffers);
	free(lane->textures);
	free(lane->programs);
	[lane->pass release];
	[lane->samples release];
	[lane->depth release];
	[lane->queue release];
	*lane = (struct metal_lane){};
}

/* The work */

static void dispatch(const struct metal_lane *lane, mtl_commands_t cmd,
		     u32 times)
{
	const mtl_compute_encoder_t enc = [cmd computeCommandEncoder];
	const struct job *job = lane->job;
	s32 which;
	u32 i;

	[enc setComputePipelineState:lane->programs[0]];
	for (i = 0; i < JOB_BUFFERS; i++) {
		which = job->binds.buffers[i].memory;
		if (which != JOB_NONE)
			[enc setBuffer:lane->buffers[which]
				 offset:job->binds.buffers[i].offset
				atIndex:i];
	}
	for (i = 0; i < JOB_TEXTURES; i++) {
		which = job->binds.textures[i];
		if (which != JOB_NONE)
			[enc setTexture:lane->textures[which] atIndex:i];
	}
	for (i = 0; i < times; i++)
		[enc dispatchThreadgroups:job->groups
			threadsPerThreadgroup:job->group];
	[enc endEncoding];
}

static void bind_stage(const struct metal_lane *lane, mtl_render_encoder_t enc,
		       const struct job_binds *binds, bool fragment)
{
	mtl_texture_t texture;
	mtl_buffer_t buffer;
	size_t offset;
	u32 i;

	for (i = 0; i < JOB_BUFFERS; i++) {
		if (binds->buffers[i].memory == JOB_NONE)
			continue;
		buffer = lane->buffers[binds->buffers[i].memory];
		offset = binds->buffers[i].offset;
		if (fragment)
			[enc setFragmentBuffer:buffer offset:offset atIndex:i];
		else
			[enc setVertexBuffer:buffer offset:offset atIndex:i];
	}
	for (i = 0; i < JOB_TEXTURES; i++) {
		if (binds->textures[i] == JOB_NONE)
			continue;
		texture = lane->textures[binds->textures[i]];
		if (fragment)
			[enc setFragmentTexture:texture atIndex:i];
		else
			[enc setVertexTexture:texture atIndex:i];
	}
}

static void draw(const struct metal_lane *lane, mtl_render_encoder_t enc,
		 size_t i)
{
	const struct job_target *target = &lane->job->target;
	const struct job_draw *d = &lane->job->draws[i];
	const MTLScissorRect all = { 0, 0, target->width, target->height };

	[enc setRenderPipelineState:lane->programs[i]];
	if (d->depth_state)
		[enc setDepthStencilState:d->depth_state];
	[enc setViewport:d->viewport];
	[enc setScissorRect:d->has_scissor ? d->scissor : all];
	[enc setCullMode:d->cull];
	[enc setFrontFacingWinding:d->front];
	bind_stage(lane, enc, &d->binds[0], false);
	bind_stage(lane, enc, &d->binds[1], true);
	if (d->indices == JOB_NONE)
		[enc drawPrimitives:MTLPrimitiveTypeTriangle
			  vertexStart:d->start
			  vertexCount:d->count
			instanceCount:d->instances];
	else
		[enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
				indexCount:d->count
				 indexType:MTLIndexTypeUInt32
			       indexBuffer:lane->buffers[d->indices]
			 indexBufferOffset:d->indices_at + 4ul * d->start
			     instanceCount:d->instances];
}

int metal_lane_run(double *us, struct metal_lane *lane, u32 times,
		   struct neu_err *err)
{
	const struct job *job = lane->job;
	mtl_render_encoder_t enc;
	mtl_commands_t cmd;
	size_t i;
	u32 k;
	int ret;

	for (i = 0; i < job->nr_memories; i++)
		if (job->memories[i].written)
			memcpy(lane->buffers[i].contents, job->memories[i].data,
			       job->memories[i].size);
	/* A kernel may leave a part of what it writes as it was. */
	for (i = 0; job->kernel && i < job->nr_images; i++) {
		if (!job->images[i].written)
			continue;
		ret = fill_image(lane->textures[i], &job->images[i],
				 lane->queue, err);
		if (ret)
			return ret;
	}
	cmd = [lane->queue commandBuffer];
	if (job->kernel)
		dispatch(lane, cmd, times);
	for (k = 0; !job->kernel && k < times; k++) {
		enc = [cmd renderCommandEncoderWithDescriptor:lane->pass];
		for (i = 0; i < job->nr_draws; i++)
			draw(lane, enc, i);
		[enc endEncoding];
	}
	return finish(us, cmd, err);
}

int metal_lane_read(struct job_result *result, struct metal_lane *lane,
		    struct neu_err *err)
{
	const struct job *job = lane->job;
	size_t i;
	int ret = 0;

	for (i = 0; i < job->nr_memories; i++)
		if (job->memories[i].written)
			memcpy(result->memories[i], lane->buffers[i].contents,
			       job->memories[i].size);
	for (i = 0; i < job->nr_images && !ret; i++)
		if (job->images[i].written)
			ret = metal_read_texture(result->images[i],
						 &job->images[i],
						 lane->textures[i], lane->queue,
						 err);
	return ret;
}
