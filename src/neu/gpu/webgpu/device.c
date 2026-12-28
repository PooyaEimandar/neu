/* The program's one Dawn device, its errors, and the kernels of a neu_gpu. */
#include "neu/gpu/webgpu/device.h"

#if defined(__EMSCRIPTEN__)
#include <emscripten/em_asm.h>
#endif

#include "neu/base/crc32.h"
#include "neu/base/parallel.h"
#include "neu/base/text.h"

#define KERNEL_NAME(name) [NEU_KERNEL_##name] = #name,

/* clang-format off */
const char *const neu_kernel_names[NEU_KERNELS] = {
	NEU_KERNELS_ALL(KERNEL_NAME)
};
/* clang-format on */

#ifdef NDEBUG
bool neu_webgpu_checks;
#else
bool neu_webgpu_checks = true;
#endif

static struct {
	pthread_mutex_t lock;
	struct neu_webgpu_device *device;
} shared = { .lock = PTHREAD_MUTEX_INITIALIZER };

/* Errors */

/* Publish the message only after it is complete. The inspector reads the
 * first one without taking the lock, until the frame loop consumes it.
 */
static void report_locked(struct neu_webgpu_device *device, const char *what,
			  WGPUStringView text)
{
	const char *message = text.data ? text.data : "";
	const size_t len = text.length == WGPU_STRLEN ? strlen(message) :
							text.length;

	if (device->nr_errors) {
		device->nr_errors = 2;
		return;
	}
	neu_scnprintf(device->error, sizeof(device->error), "%s: %.*s", what,
		      (int)min(len, sizeof(device->error)), message);
	device->nr_errors = 1;
}

void neu_webgpu_report(struct neu_webgpu_device *device, const char *what,
		       WGPUStringView text)
{
	guard(mutex)(&device->lock);
	report_locked(device, what, text);
}

int neu_webgpu_check(struct neu_webgpu_device *device, const char *what,
		     struct neu_err *err)
{
	int ret;

	if (likely(!atomic_load_explicit(&device->nr_errors,
					 memory_order_acquire)))
		return 0;
	guard(mutex)(&device->lock);
	ret = neu_fail(err, -EIO, "%s failed: %s%s", what, device->error,
		       device->nr_errors > 1 ? " (and more)" : "");
	/* Nothing works after the device is lost, so that one stays. */
	device->nr_errors = device->lost;
	return ret;
}

void neu_webgpu_poll(const struct neu_webgpu_device *device)
{
	CLASS(neu_webgpu_pool, pool)();

	wgpuInstanceProcessEvents(device->instance);
}

int neu_webgpu_made(struct neu_webgpu_device *device, const char *what,
		    struct neu_err *err)
{
	neu_webgpu_poll(device);
	return neu_webgpu_check(device, what, err);
}

static void on_error(const WGPUDevice *__maybe_unused handle,
		     WGPUErrorType __maybe_unused type, WGPUStringView text,
		     void *device, void *__maybe_unused unused)
{
	neu_webgpu_report(device, "Dawn", text);
}

static void on_lost(const WGPUDevice *__maybe_unused handle,
		    WGPUDeviceLostReason reason, WGPUStringView text,
		    void *data, void *__maybe_unused unused)
{
	struct neu_webgpu_device *device = data;

	if (reason == WGPUDeviceLostReason_Destroyed ||
	    reason == WGPUDeviceLostReason_CallbackCancelled)
		return;
	guard(mutex)(&device->lock);
	device->lost = true;
	report_locked(device, "Dawn lost the GPU", text);
}

void neu_webgpu_wait(const struct neu_webgpu_device *device, WGPUFuture future)
{
	CLASS(neu_webgpu_pool, pool)();
	WGPUFutureWaitInfo info = { .future = future };
	const WGPUWaitStatus status =
		wgpuInstanceWaitAny(device->instance, 1, &info, UINT64_MAX);

	/* It ends when the device is lost too. */
	BUG_ON(status != WGPUWaitStatus_Success);
}

/* The device */

static void on_adapter(WGPURequestAdapterStatus status, WGPUAdapter adapter,
		       WGPUStringView text, void *data,
		       void *__maybe_unused unused)
{
	struct neu_webgpu_device *device = data;

	if (status == WGPURequestAdapterStatus_Success)
		device->adapter = adapter;
	else
		neu_webgpu_report(device, "Dawn has no adapter", text);
}

static void on_device(WGPURequestDeviceStatus status, WGPUDevice handle,
		      WGPUStringView text, void *data,
		      void *__maybe_unused unused)
{
	struct neu_webgpu_device *device = data;

	if (status == WGPURequestDeviceStatus_Success)
		device->device = handle;
	else
		neu_webgpu_report(device, "Dawn has no device", text);
}

/* A browser may only tell who made the GPU, and its kind. */
static void name_device(struct neu_webgpu_device *device,
			const WGPUAdapterInfo *info)
{
	if (info->device.length)
		neu_scnprintf(device->name, sizeof(device->name), "%.*s",
			      (int)info->device.length, info->device.data);
	else
		neu_scnprintf(device->name, sizeof(device->name), "%.*s %.*s",
			      (int)info->vendor.length, info->vendor.data,
			      (int)info->architecture.length,
			      info->architecture.data);
}

static int open_adapter(struct neu_webgpu_device *device, struct neu_err *err)
{
	/* To wait for a future without a limit in time. */
	const WGPUInstanceFeatureName timed =
		WGPUInstanceFeatureName_TimedWaitAny;
	const WGPUInstanceDescriptor desc = {
		.requiredFeatureCount = 1,
		.requiredFeatures = &timed,
	};
	const WGPURequestAdapterOptions options = {
#if defined(__APPLE__)
		/* Without a GPU, Dawn can otherwise give us its no-op adapter. */
		.backendType = WGPUBackendType_Metal,
#elif defined(__linux__) && !defined(__EMSCRIPTEN__)
		.backendType = WGPUBackendType_Vulkan,
#endif
		.featureLevel = WGPUFeatureLevel_Core,
		.powerPreference = WGPUPowerPreference_HighPerformance,
	};
	const WGPURequestAdapterCallbackInfo call = {
		.mode = WGPUCallbackMode_WaitAnyOnly,
		.callback = on_adapter,
		.userdata1 = device,
	};
	WGPUAdapterInfo info = {};

	device->instance = wgpuCreateInstance(&desc);
	if (!device->instance)
		return neu_fail(err, -EIO, "Dawn did not start");
	neu_webgpu_wait(device, wgpuInstanceRequestAdapter(device->instance,
							   &options, call));
	if (!device->adapter)
		return neu_webgpu_check(device, "Opening the GPU", err);
	if (wgpuAdapterGetInfo(device->adapter, &info) == WGPUStatus_Success)
		name_device(device, &info);
	wgpuAdapterInfoFreeMembers(info);
	return 0;
}

static bool has(const struct neu_webgpu_device *device, WGPUFeatureName feature)
{
	return wgpuAdapterHasFeature(device->adapter, feature);
}

/* What is there of the features that the backend can use. */
static size_t pick_features(WGPUFeatureName out[5],
			    struct neu_webgpu_device *device)
{
	size_t nr = 0;

	out[nr++] = WGPUFeatureName_ShaderF16;
	/* 1024 texels are no whole number of 6 x 6 blocks. */
	device->has_astc =
		has(device, WGPUFeatureName_TextureCompressionASTC) &&
		has(device, WGPUFeatureName_TextureCompressionUnaligned);
	if (device->has_astc) {
		out[nr++] = WGPUFeatureName_TextureCompressionASTC;
		out[nr++] = WGPUFeatureName_TextureCompressionUnaligned;
	}
	device->has_times = has(device, WGPUFeatureName_TimestampQuery);
	if (device->has_times)
		out[nr++] = WGPUFeatureName_TimestampQuery;
#if defined(__EMSCRIPTEN__)
	/* It is no feature there, but newer browsers have the usage. */
	device->has_tiles = EM_ASM_INT(
		{ return 'TRANSIENT_ATTACHMENT' in GPUTextureUsage; });
#else
	device->has_tiles = has(device, WGPUFeatureName_TransientAttachments);
	if (device->has_tiles)
		out[nr++] = WGPUFeatureName_TransientAttachments;
#endif
	return nr;
}

static int open_device(struct neu_webgpu_device *device, struct neu_err *err)
{
#if !defined(__EMSCRIPTEN__)
	static const char *const on[] = { "skip_validation",
					  "disable_robustness" };
	/* It would round the times to a tenth of a millisecond. */
	static const char *const off[] = { "timestamp_quantization" };
	const WGPUDawnTogglesDescriptor toggles = {
		.chain.sType = WGPUSType_DawnTogglesDescriptor,
		.enabledToggleCount = neu_webgpu_checks ? 0 : ARRAY_SIZE(on),
		.enabledToggles = on,
		.disabledToggleCount = ARRAY_SIZE(off),
		.disabledToggles = off,
	};
#endif
	WGPUFeatureName features[5];
	const WGPUDeviceDescriptor desc = {
#if !defined(__EMSCRIPTEN__)
		.nextInChain = (WGPUChainedStruct *)&toggles,
#endif
		.requiredFeatureCount = pick_features(features, device),
		.requiredFeatures = features,
		.uncapturedErrorCallbackInfo = { .callback = on_error,
						 .userdata1 = device },
		.deviceLostCallbackInfo = {
			.mode = WGPUCallbackMode_AllowSpontaneous,
			.callback = on_lost,
			.userdata1 = device,
		},
	};
	const WGPURequestDeviceCallbackInfo call = {
		.mode = WGPUCallbackMode_WaitAnyOnly,
		.callback = on_device,
		.userdata1 = device,
	};

	neu_webgpu_wait(device,
			wgpuAdapterRequestDevice(device->adapter, &desc, call));
	if (!device->device)
		return neu_webgpu_check(device, "Opening the GPU", err);
	device->queue = wgpuDeviceGetQueue(device->device);
	return 0;
}

static void free_device(struct neu_webgpu_device *device)
{
	u32 i;

	for (i = 0; i < device->nr_blanks; i++)
		neu_texture_release(device->blanks[i].texture);
	for (i = 0; i < NEU_MIPS; i++)
		if (device->mips[i])
			wgpuComputePipelineRelease(device->mips[i]);
	if (device->linear)
		wgpuSamplerRelease(device->linear);
	if (device->queue)
		wgpuQueueRelease(device->queue);
	if (device->device) {
		wgpuDeviceDestroy(device->device);
		wgpuDeviceRelease(device->device);
	}
	if (device->adapter)
		wgpuAdapterRelease(device->adapter);
	if (device->instance)
		wgpuInstanceRelease(device->instance);
	pthread_mutex_destroy(&device->lock);
	free(device);
}

int neu_webgpu_device_get(struct neu_webgpu_device **out, struct neu_err *err)
{
	struct neu_webgpu_device *device;
	int ret;

	guard(mutex)(&shared.lock);
	if (!shared.device) {
		device = neu_zalloc(sizeof(*device));
		pthread_mutex_init(&device->lock, NULL);
		ret = open_adapter(device, err);
		if (!ret)
			ret = open_device(device, err);
		if (ret) {
			free_device(device);
			return ret;
		}
		shared.device = device;
	}
	shared.device->users++;
	*out = shared.device;
	return 0;
}

void neu_webgpu_device_put(struct neu_webgpu_device *device)
{
	guard(mutex)(&shared.lock);
	if (--device->users)
		return;
	shared.device = NULL;
	free_device(device);
}

/* The kernels */

/* The modules that tools/wgsl.py wrote from the same Metal text. */
static int find_text(const struct neu_wgsl_text **out, struct neu_bytes source,
		     struct neu_err *err)
{
	const u32 crc = neu_crc32(source.data, source.len);
	size_t i;

	for (i = 0; i < neu_wgsl_nr_texts; i++) {
		if (neu_wgsl_texts[i].crc == crc) {
			*out = &neu_wgsl_texts[i];
			return 0;
		}
	}
	return neu_fail(err, -EIO,
			"No WGSL was built from this shader text of %zu bytes",
			source.len);
}

static void on_kernel(WGPUCreatePipelineAsyncStatus status,
		      WGPUComputePipeline pipeline, WGPUStringView text,
		      void *data, void *__maybe_unused unused)
{
	struct neu_webgpu_program *program = data;

	if (status == WGPUCreatePipelineAsyncStatus_Success)
		program->compute = pipeline;
	else
		neu_webgpu_report(program->session->device, program->name,
				  text);
}

/* Let Dawn build a kernel on one of its threads. */
static int start_kernel(struct neu_webgpu_session *session,
			enum neu_kernel kernel, struct neu_err *err)
{
	const char *name = neu_kernel_names[kernel];
	const struct neu_wgsl_entry *entry =
		neu_wgsl_entry(session->text, name);
	const WGPUDevice device = session->device->device;
	struct neu_webgpu_program *program;
	WGPUShaderModule module;

	/* A kernel may be asked for twice. */
	if (session->kernels[kernel])
		return 0;
	if (!entry || entry->stage != WGPUShaderStage_Compute)
		return neu_fail(err, -EIO, "Missing WebGPU kernel %s", name);
	program = neu_webgpu_program(session, entry, NULL);
	session->kernels[kernel] = program;
	module = neu_webgpu_module(session->device, name, entry->text);
	program->building[0] = wgpuDeviceCreateComputePipelineAsync(
		device,
		&(WGPUComputePipelineDescriptor){
			.label = neu_webgpu_text(name),
			.layout = program->layout,
			.compute = { .module = module,
				     .entryPoint = neu_webgpu_text(name) } },
		(WGPUCreateComputePipelineAsyncCallbackInfo){
			.mode = WGPUCallbackMode_AllowProcessEvents,
			.callback = on_kernel,
			.userdata1 = program });
	program->nr_building = 1;
	wgpuShaderModuleRelease(module);
	return 0;
}

static int build_kernels(struct neu_webgpu_session *session,
			 const enum neu_kernel *kernels, size_t nr,
			 struct neu_err *err)
{
	struct neu_webgpu_program *program;
	size_t i;
	int ret = 0;

	for (i = 0; i < nr && !ret; i++)
		ret = start_kernel(session, kernels[i], err);
	for (i = 0; i < NEU_KERNELS; i++) {
		program = session->kernels[i];
		if (!program)
			continue;
		neu_webgpu_wait(session->device, program->building[0]);
		program->nr_building = 0;
	}
	return ret   ?:
		       neu_webgpu_made(session->device, "WebGPU compilation",
				       err);
}

int neu_gpu_compile(struct neu_gpu *gpu, struct neu_bytes source,
		    const enum neu_kernel *kernels, size_t nr,
		    struct neu_err *err)
{
	struct neu_webgpu_session *session;
	int ret;

	*gpu = (struct neu_gpu){};
	session = neu_zalloc(sizeof(*session));
	ret = find_text(&session->text, source, err);
	if (!ret)
		ret = neu_webgpu_device_get(&session->device, err);
	if (ret) {
		free(session);
		return ret;
	}
	gpu->session = session;
	neu_webgpu_groups_init(&session->groups);
	neu_webgpu_lists_init(session);
	ret = build_kernels(session, kernels, nr, err);
	if (ret)
		neu_gpu_destroy(gpu);
	return ret;
}

void neu_gpu_destroy(struct neu_gpu *gpu)
{
	struct neu_webgpu_session *session = gpu->session;
	struct neu_err err;
	size_t i;

	if (!session)
		return;
	neu_webgpu_settle(session);
	neu_webgpu_lists_destroy(session);
	/* A lost device may be why we are here. Others are mistakes of ours. */
	if (neu_webgpu_made(session->device, "The last work", &err) &&
	    !session->device->lost)
		neu_panic(__FILE__, __LINE__, "%s", err.msg);
	neu_gpu_drop(gpu, 0);
	free(gpu->slots);
	neu_webgpu_groups_destroy(&session->groups);
	for (i = 0; i < NEU_KERNELS; i++)
		neu_webgpu_drop_program(session->kernels[i]);
	free(session->building);
	neu_webgpu_device_put(session->device);
	free(session);
	*gpu = (struct neu_gpu){};
}

const char *neu_gpu_device_name(const struct neu_gpu *gpu)
{
	return gpu->session->device->name;
}

u8 neu_gpu_samples(const struct neu_gpu *gpu)
{
	/* Every WebGPU device has them. */
	(void)gpu;
	return 4;
}

bool neu_gpu_has_astc(const struct neu_gpu *gpu)
{
	return gpu->session->device->has_astc;
}
