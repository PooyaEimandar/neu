/* The device, its pipelines and buffers, and kernel dispatch. */
#include "neu/gpu/gpu.h"

#include "neu/base/file.h"

#define KERNEL_NAME(name) [NEU_KERNEL_##name] = #name,

/* clang-format off */
const char *const neu_kernel_names[NEU_KERNELS] = {
	NEU_KERNELS_ALL(KERNEL_NAME)
};
/* clang-format on */

static int build_library(struct neu_gpu *gpu, struct neu_bytes source,
			 struct neu_err *err)
{
	MTLCompileOptions *options;
	NSError *error = nil;
	NSString *text;

	text = [[NSString alloc] initWithBytes:source.data
					length:source.len
				      encoding:NSUTF8StringEncoding];
	options = [[MTLCompileOptions alloc] init];
	options.languageVersion = MTLLanguageVersion3_1;
	/* Two passes that compare depths for equality rely on [[invariant]]. */
	options.preserveInvariance = YES;
	gpu->library = [gpu->device newLibraryWithSource:text ?: @""
						 options:options
						   error:&error];
	[options release];
	[text release];
	if (!gpu->library)
		return neu_fail(err, -EIO, "Metal compilation failed: %s",
				neu_objc_describe(error));
	return 0;
}

static int build_pipeline(struct neu_gpu *gpu, enum neu_kernel kernel,
			  struct neu_err *err)
{
	const char *name = neu_kernel_names[kernel];
	id<MTLFunction> function;
	NSError *error = nil;

	/* A kernel may be asked for twice. */
	if (gpu->pipes[kernel])
		return 0;
	function = [gpu->library newFunctionWithName:@(name)];
	if (!function)
		return neu_fail(err, -EIO, "Missing Metal kernel %s", name);
	gpu->pipes[kernel] = [gpu->device
		newComputePipelineStateWithFunction:function
					      error:&error];
	[function release];
	if (!gpu->pipes[kernel])
		return neu_fail(err, -EIO, "Metal pipeline %s: %s", name,
				neu_objc_describe(error));
	return 0;
}

static int compile(struct neu_gpu *gpu, struct neu_bytes source,
		   const enum neu_kernel *kernels, size_t nr,
		   struct neu_err *err)
{
	size_t i;
	int ret;

	gpu->device = MTLCreateSystemDefaultDevice();
	if (!gpu->device)
		return neu_fail(err, -EIO, "No Metal device available");
	gpu->queue = [gpu->device newCommandQueue];
	if (!gpu->queue)
		return neu_fail(err, -EIO, "Metal command queue unavailable");
	ret = build_library(gpu, source, err);
	for (i = 0; i < nr && !ret; i++)
		ret = build_pipeline(gpu, kernels[i], err);
	return ret;
}

int neu_gpu_compile(struct neu_gpu *gpu, struct neu_bytes source,
		    const enum neu_kernel *kernels, size_t nr,
		    struct neu_err *err)
{
	int ret;

	*gpu = (struct neu_gpu){};
	@autoreleasepool {
		ret = compile(gpu, source, kernels, nr, err);
		if (ret)
			neu_gpu_destroy(gpu);
	}
	return ret;
}

void neu_gpu_destroy(struct neu_gpu *gpu)
{
	size_t i;

	neu_gpu_drop(gpu, 0);
	free(gpu->slots);
	for (i = 0; i < NEU_KERNELS; i++)
		[gpu->pipes[i] release];
	[gpu->queue release];
	[gpu->library release];
	[gpu->device release];
	*gpu = (struct neu_gpu){};
}

const char *neu_gpu_device_name(const struct neu_gpu *gpu)
{
	return gpu->device.name.UTF8String;
}

u8 neu_gpu_samples(const struct neu_gpu *gpu)
{
	return [gpu->device supportsTextureSampleCount:4] ? 4 : 1;
}

bool neu_gpu_has_astc(const struct neu_gpu *gpu)
{
	return [gpu->device supportsFamily:MTLGPUFamilyApple2];
}

static mtl_compute_pipeline_t pipeline(const struct neu_gpu *gpu,
				       enum neu_kernel kernel)
{
	const mtl_compute_pipeline_t pipe = gpu->pipes[kernel];

	if (unlikely(!pipe))
		neu_panic(__FILE__, __LINE__, "Missing Metal kernel %s",
			  neu_kernel_names[kernel]);
	return pipe;
}

#if NEU_PATH_REFERENCE
size_t neu_gpu_simd_width(const struct neu_gpu *gpu, enum neu_kernel kernel)
{
	return pipeline(gpu, kernel).threadExecutionWidth;
}
#endif

int neu_gpu_alloc(u32 *id, struct neu_gpu *gpu, size_t n, struct neu_err *err)
{
	const size_t slot = gpu->nr_slots;
	neu_buffer_t buffer;

	buffer = [gpu->device newBufferWithLength:n
					  options:MTLResourceStorageModeShared];
	if (!buffer)
		return neu_fail(err, -EIO,
				"Metal allocation failed for %zu bytes", n);
	gpu->slots = neu_grow(gpu->slots, &gpu->cap_slots, slot + 1,
			      sizeof(*gpu->slots));
	gpu->slots[slot] = (struct neu_gpu_slot){
		.buffer = buffer,
		.data = buffer.contents,
		.len = buffer.length,
	};
	gpu->nr_slots = slot + 1;
	*id = (u32)slot;
	return 0;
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
	const size_t mark = neu_gpu_mark(gpu);
	int ret;

	ret = neu_gpu_alloc(id, gpu, n, err);
	if (ret)
		return ret;
	ret = neu_read_exact(file, neu_gpu_data(gpu, *id), n, err);
	if (ret)
		neu_gpu_drop(gpu, mark);
	return ret;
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
		[gpu->slots[--gpu->nr_slots].buffer release];
}

void neu_gpu_write(const struct neu_gpu *gpu, u32 id, const void *data,
		   size_t len)
{
	BUG_ON(len > neu_gpu_len(gpu, id) ||
	       (!IS_MULTIPLE(len, 4) && len != neu_gpu_len(gpu, id)));
	memcpy(neu_gpu_data(gpu, id), data, len);
}

/*
 * The GPU copies the bytes out. That reads the buffer, so Metal starts it when
 * all earlier commands that write the buffer are done.
 */
static int read_back(void *out, const struct neu_gpu *gpu, neu_buffer_t buffer,
		     size_t len, struct neu_err *err)
{
	id<MTLBuffer> copy __free(objc) = [gpu->device
		newBufferWithLength:len
			    options:MTLResourceStorageModeShared];
	neu_blit_t blit;
	neu_cmd_t cmd;
	int ret;

	if (!copy)
		return neu_fail(err, -EIO,
				"Metal allocation failed for %zu bytes", len);
	ret = neu_gpu_command(&cmd, gpu, err);
	if (ret)
		return ret;
	blit = neu_blit_begin(cmd);
	if (!blit)
		return neu_fail(err, -EIO, "No blit encoder");
	[blit copyFromBuffer:buffer
		     sourceOffset:0
			 toBuffer:copy
		destinationOffset:0
			     size:len];
	neu_blit_end(blit);
	neu_cmd_commit(cmd);
	ret = neu_gpu_wait(NULL, cmd, err);
	if (!ret)
		memcpy(out, copy.contents, len);
	return ret;
}

int neu_gpu_read(void *out, const struct neu_gpu *gpu, u32 id, size_t len,
		 struct neu_err *err)
{
	int ret;

	BUG_ON(len > neu_gpu_len(gpu, id) || !IS_MULTIPLE(len, 4));
	NEU_POOL {
		ret = read_back(out, gpu, neu_gpu_buffer(gpu, id), len, err);
	}
	return ret;
}

void neu_gpu_run(const struct neu_gpu *gpu, neu_compute_t enc,
		 enum neu_kernel kernel, const u32 *buffers, size_t nr,
		 const s32 *args, size_t nr_args, size_t t, size_t x, size_t y)
{
	static const NSUInteger offsets[NEU_GPU_BINDINGS];
	neu_buffer_t bound[NEU_GPU_BINDINGS];
	size_t i;

	[enc setComputePipelineState:pipeline(gpu, kernel)];
	/*
	 * All buffer indices match the fixed signatures in the shaders. Command
	 * buffers retain the resources until completion. Metal copies the
	 * inline arguments.
	 */
	BUG_ON(nr > NEU_GPU_BINDINGS);
	for (i = 0; i < nr; i++)
		bound[i] = neu_gpu_buffer(gpu, buffers[i]);
	if (nr)
		[enc setBuffers:bound
			  offsets:offsets
			withRange:NSMakeRange(0, nr)];
	if (nr_args)
		[enc setBytes:args length:nr_args * sizeof(*args) atIndex:nr];
	[enc dispatchThreadgroups:MTLSizeMake(x, y, 1)
		threadsPerThreadgroup:MTLSizeMake(t, 1, 1)];
}

int neu_gpu_command(neu_cmd_t *cmd, const struct neu_gpu *gpu,
		    struct neu_err *err)
{
	*cmd = [gpu->queue commandBuffer];
	if (!*cmd)
		return neu_fail(err, -EIO, "No command buffer");
	return 0;
}

int neu_gpu_begin(struct neu_pass *pass, const struct neu_gpu *gpu,
		  struct neu_err *err)
{
	int ret;

	ret = neu_gpu_command(&pass->cmd, gpu, err);
	if (ret)
		return ret;
	pass->enc = [pass->cmd computeCommandEncoder];
	if (!pass->enc)
		return neu_fail(err, -EIO, "No compute encoder");
	return 0;
}

int neu_gpu_finish(double *seconds, neu_cmd_t cmd, neu_compute_t enc,
		   struct neu_err *err)
{
	[enc endEncoding];
	[cmd commit];
	return neu_gpu_wait(seconds, cmd, err);
}

int neu_gpu_wait(double *seconds, neu_cmd_t cmd, struct neu_err *err)
{
	NSError *error;

	[cmd waitUntilCompleted];
	error = cmd.error;
	if (error)
		return neu_fail(err, -EIO, "GPU submission failed: %s",
				neu_objc_describe(error));
	if (seconds)
		*seconds = cmd.GPUEndTime - cmd.GPUStartTime;
	return 0;
}
