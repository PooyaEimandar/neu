#include "dawn.h"

#include <stdio.h>
#include <string.h>

#include "neu/base/parallel.h"

enum { TICKS = 2 * sizeof(u64) };

/* Device loss can arrive on a Dawn thread while the test checks errors. */
static pthread_mutex_t error_lock = PTHREAD_MUTEX_INITIALIZER;

/*
 * What came after the first version of the language, as far as Dawn can switch
 * it off. test_wgsl.py looks for the rest in the text.
 */
static const char *const later[] = {
	"buffer_view",	       "linear_indexing",    "subgroup_id",
	"subgroup_uniformity", "swizzle_assignment", "texture_and_sampler_let",
};

static int wait_for(const struct dawn *dawn, WGPUFuture future,
		    struct neu_err *err)
{
	WGPUFutureWaitInfo info = { .future = future };

	if (wgpuInstanceWaitAny(dawn->instance, 1, &info, UINT64_MAX) !=
	    WGPUWaitStatus_Success)
		return neu_fail(err, -EIO, "Waiting for Dawn failed");
	return 0;
}

static void note(struct dawn *dawn, const char *what, WGPUStringView text)
{
	guard(mutex)(&error_lock);
	if (dawn->nr_errors) {
		dawn->nr_errors = 2;
		return;
	}
	snprintf(dawn->error, sizeof(dawn->error), "%s: %.*s", what,
		 (int)min(text.length, sizeof(dawn->error)),
		 text.data ? text.data : "");
	dawn->nr_errors = 1;
}

static void on_error(const WGPUDevice *__maybe_unused device,
		     WGPUErrorType __maybe_unused type, WGPUStringView text,
		     void *dawn, void *__maybe_unused unused)
{
	note(dawn, "Dawn", text);
}

static void on_lost(const WGPUDevice *__maybe_unused device,
		    WGPUDeviceLostReason reason, WGPUStringView text,
		    void *dawn, void *__maybe_unused unused)
{
	if (reason != WGPUDeviceLostReason_Destroyed &&
	    reason != WGPUDeviceLostReason_CallbackCancelled)
		note(dawn, "Dawn lost the device", text);
}

static void on_adapter(WGPURequestAdapterStatus status, WGPUAdapter adapter,
		       WGPUStringView text, void *dawn,
		       void *__maybe_unused unused)
{
	if (status == WGPURequestAdapterStatus_Success)
		((struct dawn *)dawn)->adapter = adapter;
	else
		note(dawn, "Dawn has no adapter", text);
}

static void on_device(WGPURequestDeviceStatus status, WGPUDevice device,
		      WGPUStringView text, void *dawn,
		      void *__maybe_unused unused)
{
	if (status == WGPURequestDeviceStatus_Success)
		((struct dawn *)dawn)->device = device;
	else
		note(dawn, "Dawn has no device", text);
}

static int open_adapter(struct dawn *dawn, enum dawn_kind kind,
			struct neu_err *err)
{
	const WGPUInstanceFeatureName timed =
		WGPUInstanceFeatureName_TimedWaitAny;
	const WGPUDawnWGSLBlocklist block = {
		.chain.sType = WGPUSType_DawnWGSLBlocklist,
		.blocklistedFeatureCount = ARRAY_SIZE(later),
		.blocklistedFeatures = later,
	};
	const WGPUInstanceDescriptor instance = {
		.nextInChain = (WGPUChainedStruct *)&block,
		.requiredFeatureCount = 1,
		.requiredFeatures = &timed,
	};
	const WGPURequestAdapterOptions options = {
		.backendType = kind == DAWN_NULL ? WGPUBackendType_Null :
						   WGPUBackendType_Metal,
		.featureLevel = WGPUFeatureLevel_Core,
		.powerPreference = WGPUPowerPreference_HighPerformance,
	};
	const WGPURequestAdapterCallbackInfo call = {
		.mode = WGPUCallbackMode_WaitAnyOnly,
		.callback = on_adapter,
		.userdata1 = dawn,
	};
	WGPUFuture future;
	int ret;

	dawn->instance = wgpuCreateInstance(&instance);
	if (!dawn->instance)
		return neu_fail(err, -EIO, "Dawn did not start");
	future = wgpuInstanceRequestAdapter(dawn->instance, &options, call);
	ret = wait_for(dawn, future, err);
	return ret ?: dawn_errors(dawn, "opening the GPU", err);
}

static size_t pick_features(WGPUFeatureName out[4], WGPUAdapter adapter)
{
	size_t nr = 0;

	out[nr++] = WGPUFeatureName_ShaderF16;
	out[nr++] = WGPUFeatureName_TextureCompressionASTC;
	/* 1024 texels are no whole number of 6 x 6 blocks. */
	out[nr++] = WGPUFeatureName_TextureCompressionUnaligned;
	if (wgpuAdapterHasFeature(adapter, WGPUFeatureName_TimestampQuery))
		out[nr++] = WGPUFeatureName_TimestampQuery;
	return nr;
}

static int open_device(struct dawn *dawn, enum dawn_kind kind,
		       struct neu_err *err)
{
	static const char *const on[] = { "skip_validation",
					  "disable_robustness" };
	/* Rounded times are of no use here. */
	static const char *const off[] = { "timestamp_quantization" };
	WGPUFeatureName features[4];
	const WGPUDawnTogglesDescriptor toggles = {
		.chain.sType = WGPUSType_DawnTogglesDescriptor,
		.enabledToggleCount = kind == DAWN_FAST ? ARRAY_SIZE(on) : 0,
		.enabledToggles = on,
		.disabledToggleCount = ARRAY_SIZE(off),
		.disabledToggles = off,
	};
	const WGPUDeviceDescriptor desc = {
		.nextInChain = (WGPUChainedStruct *)&toggles,
		.requiredFeatureCount = pick_features(features, dawn->adapter),
		.requiredFeatures = features,
		.uncapturedErrorCallbackInfo = { .callback = on_error,
						 .userdata1 = dawn },
		.deviceLostCallbackInfo = {
			.mode = WGPUCallbackMode_AllowSpontaneous,
			.callback = on_lost,
			.userdata1 = dawn,
		},
	};
	const WGPURequestDeviceCallbackInfo call = {
		.mode = WGPUCallbackMode_WaitAnyOnly,
		.callback = on_device,
		.userdata1 = dawn,
	};
	WGPUFuture future;
	int ret;

	future = wgpuAdapterRequestDevice(dawn->adapter, &desc, call);
	ret = wait_for(dawn, future, err);
	if (!ret)
		ret = dawn_errors(dawn, "opening the device", err);
	if (ret)
		return ret;
	dawn->queue = wgpuDeviceGetQueue(dawn->device);
	return 0;
}

static void open_ticks(struct dawn *dawn)
{
	const WGPUQuerySetDescriptor desc = {
		.type = WGPUQueryType_Timestamp,
		.count = 2,
	};

	dawn->ticks = wgpuDeviceCreateQuerySet(dawn->device, &desc);
	dawn->resolved = dawn_buffer(dawn, TICKS,
				     WGPUBufferUsage_QueryResolve |
					     WGPUBufferUsage_CopySrc);
	dawn->times = dawn_buffer(
		dawn, TICKS, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
}

int dawn_open(struct dawn *dawn, enum dawn_kind kind, struct neu_err *err)
{
	int ret;

	*dawn = (struct dawn){};
	ret = open_adapter(dawn, kind, err);
	if (!ret)
		ret = open_device(dawn, kind, err);
	if (!ret && kind != DAWN_NULL &&
	    wgpuDeviceHasFeature(dawn->device,
				 WGPUFeatureName_TimestampQuery)) {
		open_ticks(dawn);
		ret = dawn_errors(dawn, "opening the clock", err);
	}
	if (ret)
		dawn_close(dawn);
	return ret;
}

void dawn_close(struct dawn *dawn)
{
	if (dawn->times)
		wgpuBufferRelease(dawn->times);
	if (dawn->resolved)
		wgpuBufferRelease(dawn->resolved);
	if (dawn->ticks)
		wgpuQuerySetRelease(dawn->ticks);
	if (dawn->queue)
		wgpuQueueRelease(dawn->queue);
	if (dawn->device)
		wgpuDeviceRelease(dawn->device);
	if (dawn->adapter)
		wgpuAdapterRelease(dawn->adapter);
	if (dawn->instance)
		wgpuInstanceRelease(dawn->instance);
	*dawn = (struct dawn){};
}

int dawn_errors(struct dawn *dawn, const char *what, struct neu_err *err)
{
	u32 nr;

	wgpuInstanceProcessEvents(dawn->instance);
	guard(mutex)(&error_lock);
	nr = dawn->nr_errors;
	if (!nr)
		return 0;
	dawn->nr_errors = 0;
	return neu_fail(err, -EIO, "%s: %s%s", what, dawn->error,
			nr > 1 ? " (and more)" : "");
}

static void on_done(WGPUQueueWorkDoneStatus status, WGPUStringView text,
		    void *dawn, void *__maybe_unused unused)
{
	if (status != WGPUQueueWorkDoneStatus_Success)
		note(dawn, "Dawn's work failed", text);
}

int dawn_finish(struct dawn *dawn, struct neu_err *err)
{
	const WGPUQueueWorkDoneCallbackInfo call = {
		.mode = WGPUCallbackMode_WaitAnyOnly,
		.callback = on_done,
		.userdata1 = dawn,
	};
	int ret;

	ret = wait_for(dawn, wgpuQueueOnSubmittedWorkDone(dawn->queue, call),
		       err);
	return ret ?: dawn_errors(dawn, "running on the GPU", err);
}

/* The bind group layouts */

static bool filters(const struct neu_wgsl_sampler *s)
{
	return s->filter == WGPUFilterMode_Linear ||
	       s->mip == WGPUMipmapFilterMode_Linear;
}

static WGPUBindGroupLayoutEntry layout_entry(const struct neu_wgsl_slot *slot,
					     WGPUShaderStage stage)
{
	static const WGPUBufferBindingType types[] = {
		[NEU_WGSL_UNIFORM] = WGPUBufferBindingType_Uniform,
		[NEU_WGSL_STORAGE] = WGPUBufferBindingType_Storage,
		[NEU_WGSL_READ_STORAGE] = WGPUBufferBindingType_ReadOnlyStorage,
	};
	WGPUBindGroupLayoutEntry entry = {
		.binding = slot->binding,
		.visibility = stage,
	};

	switch (slot->kind) {
	case NEU_WGSL_UNIFORM:
	case NEU_WGSL_STORAGE:
	case NEU_WGSL_READ_STORAGE:
		entry.buffer.type = types[slot->kind];
		entry.buffer.minBindingSize = slot->bytes;
		break;
	case NEU_WGSL_TEXTURE:
		entry.texture.sampleType = slot->sample;
		entry.texture.viewDimension = slot->dimension;
		break;
	case NEU_WGSL_STORAGE_TEXTURE:
		entry.storageTexture.access =
			WGPUStorageTextureAccess_WriteOnly;
		entry.storageTexture.format = slot->format;
		entry.storageTexture.viewDimension = slot->dimension;
		break;
	case NEU_WGSL_SAMPLER:
		entry.sampler.type =
			slot->sampler.compare ?
				WGPUSamplerBindingType_Comparison :
			filters(&slot->sampler) ?
				WGPUSamplerBindingType_Filtering :
				WGPUSamplerBindingType_NonFiltering;
		break;
	}
	return entry;
}

/* Lay the slots of all stages out, group by group. */
static void build_layout(struct dawn_program *program, struct dawn *dawn)
{
	WGPUBindGroupLayoutEntry entries[128];
	WGPUBindGroupLayoutDescriptor group = { .entries = entries };
	const WGPUPipelineLayoutDescriptor desc = {
		.bindGroupLayoutCount = NEU_WGSL_GROUPS,
		.bindGroupLayouts = program->groups,
	};
	const struct neu_wgsl_entry *stage;
	size_t s, i;
	u32 g;

	for (g = 0; g < NEU_WGSL_GROUPS; g++) {
		group.entryCount = 0;
		for (s = 0; s < ARRAY_SIZE(program->stages); s++) {
			stage = program->stages[s];
			for (i = 0; stage && i < stage->nr_slots; i++) {
				if (stage->slots[i].group != g)
					continue;
				BUG_ON(group.entryCount == ARRAY_SIZE(entries));
				entries[group.entryCount++] = layout_entry(
					&stage->slots[i], stage->stage);
			}
		}
		program->groups[g] =
			wgpuDeviceCreateBindGroupLayout(dawn->device, &group);
	}
	program->layout = wgpuDeviceCreatePipelineLayout(dawn->device, &desc);
}

static WGPUStringView view(const char *text)
{
	return (WGPUStringView){ .data = text, .length = WGPU_STRLEN };
}

static WGPUShaderModule build_module(struct dawn *dawn,
				     const struct neu_wgsl_entry *entry)
{
	const WGPUShaderSourceWGSL source = {
		.chain.sType = WGPUSType_ShaderSourceWGSL,
		.code = { .data = (const char *)entry->text.data,
			  .length = entry->text.len },
	};
	const WGPUShaderModuleDescriptor desc = {
		.nextInChain = (WGPUChainedStruct *)&source,
		.label = view(entry->name),
	};

	return wgpuDeviceCreateShaderModule(dawn->device, &desc);
}

int dawn_build_compute(struct dawn_program *program, struct dawn *dawn,
		       const struct neu_wgsl_entry *kernel, struct neu_err *err)
{
	const WGPUShaderModule module = build_module(dawn, kernel);
	WGPUComputePipelineDescriptor desc = {
		.label = view(kernel->name),
		.compute = { .module = module,
			     .entryPoint = view(kernel->name) },
	};

	*program = (struct dawn_program){ .stages = { kernel } };
	build_layout(program, dawn);
	desc.layout = program->layout;
	program->compute = wgpuDeviceCreateComputePipeline(dawn->device, &desc);
	wgpuShaderModuleRelease(module);
	return dawn_errors(dawn, kernel->name, err);
}

int dawn_build_render(struct dawn_program *program, struct dawn *dawn,
		      const struct neu_wgsl_entry *vertex,
		      const struct neu_wgsl_entry *fragment,
		      const struct dawn_target *target, struct neu_err *err)
{
	const WGPUShaderModule first = build_module(dawn, vertex);
	const WGPUShaderModule second =
		fragment ? build_module(dawn, fragment) : NULL;
	const WGPUColorTargetState color = {
		.format = target->color,
		.blend = target->blend,
		.writeMask = target->mask,
	};
	const WGPUFragmentState pixels = {
		.module = second,
		.entryPoint = view(fragment ? fragment->name : NULL),
		.targetCount = 1,
		.targets = &color,
	};
	const WGPUDepthStencilState depth = {
		.format = target->depth,
		.depthWriteEnabled = target->depth_write ?
					     WGPUOptionalBool_True :
					     WGPUOptionalBool_False,
		.depthCompare = target->compare,
	};
	WGPURenderPipelineDescriptor desc = {
		.label = view(vertex->name),
		.vertex = { .module = first, .entryPoint = view(vertex->name) },
		.primitive = { .topology = WGPUPrimitiveTopology_TriangleList,
			       .cullMode = target->cull,
			       .frontFace = target->front },
		.depthStencil = target->depth ? &depth : NULL,
		.multisample = { .count = target->samples, .mask = ~0u },
		.fragment = fragment ? &pixels : NULL,
	};

	*program = (struct dawn_program){ .stages = { vertex, fragment } };
	build_layout(program, dawn);
	desc.layout = program->layout;
	program->render = wgpuDeviceCreateRenderPipeline(dawn->device, &desc);
	wgpuShaderModuleRelease(first);
	if (second)
		wgpuShaderModuleRelease(second);
	return dawn_errors(dawn, vertex->name, err);
}

void dawn_drop_program(struct dawn_program *program)
{
	u32 g;

	if (program->compute)
		wgpuComputePipelineRelease(program->compute);
	if (program->render)
		wgpuRenderPipelineRelease(program->render);
	if (program->layout)
		wgpuPipelineLayoutRelease(program->layout);
	for (g = 0; g < NEU_WGSL_GROUPS; g++)
		if (program->groups[g])
			wgpuBindGroupLayoutRelease(program->groups[g]);
	*program = (struct dawn_program){};
}

/* Buffers, samplers and times */

WGPUBuffer dawn_buffer(struct dawn *dawn, size_t size, WGPUBufferUsage usage)
{
	const WGPUBufferDescriptor desc = { .usage = usage, .size = size };

	return wgpuDeviceCreateBuffer(dawn->device, &desc);
}

WGPUSampler dawn_sampler(struct dawn *dawn,
			 const struct neu_wgsl_sampler *sampler)
{
	const WGPUSamplerDescriptor desc = {
		.addressModeU = sampler->address,
		.addressModeV = sampler->address,
		.addressModeW = sampler->address,
		.magFilter = sampler->filter,
		.minFilter = sampler->filter,
		.mipmapFilter = sampler->mip,
		.lodMaxClamp = sampler->max_level,
		.compare = sampler->compare,
		.maxAnisotropy = sampler->anisotropy,
	};

	return wgpuDeviceCreateSampler(dawn->device, &desc);
}

static void on_mapped(WGPUMapAsyncStatus status, WGPUStringView text,
		      void *dawn, void *__maybe_unused unused)
{
	if (status != WGPUMapAsyncStatus_Success)
		note(dawn, "Dawn mapped no buffer", text);
}

static int read_mapped(void *to, struct dawn *dawn, WGPUBuffer buffer,
		       size_t size, struct neu_err *err)
{
	const WGPUBufferMapCallbackInfo call = {
		.mode = WGPUCallbackMode_WaitAnyOnly,
		.callback = on_mapped,
		.userdata1 = dawn,
	};
	const void *from;
	WGPUFuture future;
	int ret;

	future = wgpuBufferMapAsync(buffer, WGPUMapMode_Read, 0, size, call);
	ret = wait_for(dawn, future, err);
	if (!ret)
		ret = dawn_errors(dawn, "reading a buffer", err);
	if (ret)
		return ret;
	from = wgpuBufferGetConstMappedRange(buffer, 0, size);
	if (!from)
		return neu_fail(err, -EIO, "Dawn mapped nothing");
	memcpy(to, from, size);
	wgpuBufferUnmap(buffer);
	return 0;
}

int dawn_read_buffer(void *to, struct dawn *dawn, WGPUBuffer buffer,
		     size_t size, struct neu_err *err)
{
	const WGPUCommandEncoder encoder =
		wgpuDeviceCreateCommandEncoder(dawn->device, NULL);
	const WGPUBuffer copy = dawn_buffer(
		dawn, size, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
	int ret;

	wgpuCommandEncoderCopyBufferToBuffer(encoder, buffer, 0, copy, 0, size);
	dawn_submit(dawn, encoder);
	ret = read_mapped(to, dawn, copy, size, err);
	wgpuBufferRelease(copy);
	return ret;
}

void dawn_submit(struct dawn *dawn, WGPUCommandEncoder encoder)
{
	const WGPUCommandBuffer commands =
		wgpuCommandEncoderFinish(encoder, NULL);

	wgpuQueueSubmit(dawn->queue, 1, &commands);
	wgpuCommandBufferRelease(commands);
	wgpuCommandEncoderRelease(encoder);
}

int dawn_time(double *us, struct dawn *dawn, struct neu_err *err)
{
	const WGPUCommandEncoder encoder =
		wgpuDeviceCreateCommandEncoder(dawn->device, NULL);
	u64 at[2];
	int ret;

	wgpuCommandEncoderResolveQuerySet(encoder, dawn->ticks, 0, 2,
					  dawn->resolved, 0);
	wgpuCommandEncoderCopyBufferToBuffer(encoder, dawn->resolved, 0,
					     dawn->times, 0, TICKS);
	dawn_submit(dawn, encoder);
	ret = read_mapped(at, dawn, dawn->times, TICKS, err);
	if (!ret)
		*us = (double)(at[1] - at[0]) * 1e-3;
	return ret;
}
