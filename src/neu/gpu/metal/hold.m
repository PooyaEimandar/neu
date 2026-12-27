#include "neu/gpu/metal/objc.h"

#include "neu/gpu/hold.h"

#include <stdatomic.h>
#include <time.h>

#include "neu/base/mem.h"
#include "neu/base/num.h"
#include "neu/base/parallel.h"
#include "neu/base/text.h"

static const char source[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"kernel void hold(device float *out, constant uint &rounds, uint i [[thread_position_in_grid]]) {\n"
	"    float x = float(i) * 1e-4f;\n"
	"    for (uint k = 0; k < rounds; k++) x = fract(x * 1.618034f + sin(x) + .37f);\n"
	"    out[i] = x;\n"
	"}\n";

/* Threads of a dispatch, and of a group. */
enum { THREADS = 1 << 16, GROUP = 256 };

/* A dispatch stays short, so real work submitted meanwhile starts at once. */
#define SLICE 0.00025

/* Rounds of the kernel's loop, which set how long a slice takes. */
enum { FIRST_ROUNDS = 64, LEAST_ROUNDS = 4, MOST_ROUNDS = 1 << 16 };

struct neu_hold_shared {
	atomic_bool stop;
	/* When filling ends, in nanoseconds after @epoch. */
	_Atomic(u64) until;
	_Atomic(u64) slices;
	_Atomic(u64) busy_ns;
	/* On the monotonic clock. It never changes. */
	u64 epoch;

	/* Wakes the sleeping worker. @signal is the pending wake-up. */
	pthread_mutex_t mutex;
	pthread_cond_t wake;
	bool signal;
};

/* What the worker submits with. */
struct filler {
	id<MTLCommandQueue> queue;
	id<MTLComputePipelineState> pipeline;
	id<MTLBuffer> out;
};

static u64 since(u64 epoch)
{
	return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - epoch;
}

static void unpark(struct neu_hold_shared *shared)
{
	scoped_guard(mutex, &shared->mutex) shared->signal = true;
	pthread_cond_signal(&shared->wake);
}

/* Sleep until unpark(). The timeout only bounds shutdown. */
static void park(struct neu_hold_shared *shared)
{
	const struct timespec timeout = { .tv_nsec = 100 * 1000 * 1000 };

	guard(mutex)(&shared->mutex);
	while (!shared->signal) {
		if (pthread_cond_timedwait_relative_np(
			    &shared->wake, &shared->mutex, &timeout))
			break;
	}
	shared->signal = false;
}

/* Commit one dispatch. The caller releases it. nil when there is none. */
static id<MTLCommandBuffer> submit(const struct filler *filler, u32 rounds,
				   struct neu_err *err) NS_RETURNS_RETAINED;

static id<MTLCommandBuffer> submit(const struct filler *filler, u32 rounds,
				   struct neu_err *err)
{
	const id<MTLCommandBuffer> cmd = [filler->queue commandBuffer];
	id<MTLComputeCommandEncoder> enc;

	if (!cmd) {
		neu_fail(err, -EIO, "No GPU hold command");
		return nil;
	}
	enc = [cmd computeCommandEncoder];
	if (!enc) {
		neu_fail(err, -EIO, "No GPU hold encoder");
		return nil;
	}
	[enc setComputePipelineState:filler->pipeline];
	/* One float per thread. Metal copies the inline constant. */
	[enc setBuffer:filler->out offset:0 atIndex:0];
	[enc setBytes:&rounds length:sizeof(rounds) atIndex:1];
	[enc dispatchThreadgroups:MTLSizeMake(THREADS / GROUP, 1, 1)
		threadsPerThreadgroup:MTLSizeMake(GROUP, 1, 1)];
	[enc endEncoding];
	[cmd commit];
	return [cmd retain];
}

/*
 * Submit slices while the owner asks for them. A second slice stays queued
 * behind the running one, so the device never idles inside a window while this
 * thread wakes up.
 */
static int fill(struct neu_hold_shared *shared, const struct filler *filler,
		struct neu_err *err)
{
	id<MTLCommandBuffer> running __free(objc) = nil;
	u32 rounds = FIRST_ROUNDS;
	double seconds;
	bool filling;

	while (!atomic_load_explicit(&shared->stop, memory_order_acquire)) {
		filling = since(shared->epoch) <
			  atomic_load_explicit(&shared->until,
					       memory_order_acquire);
		if (!filling && !running) {
			park(shared);
			continue;
		}
		@autoreleasepool {
			id<MTLCommandBuffer> cmd __free(objc) =
				no_free_ptr(running);

			if (filling) {
				running = submit(filler, rounds, err);
				if (!running)
					return -EIO;
			}
			if (!cmd)
				continue;
			[cmd waitUntilCompleted];
			if (cmd.error)
				return neu_fail(err, -EIO, "%s",
						neu_objc_describe(cmd.error));
			seconds = cmd.GPUEndTime - cmd.GPUStartTime;
		}
		atomic_fetch_add_explicit(&shared->slices, 1,
					  memory_order_relaxed);
		atomic_fetch_add_explicit(&shared->busy_ns,
					  sat_u64(seconds * 1e9),
					  memory_order_relaxed);
		/* Keep the slice length as the clock changes. */
		if (seconds > 0.0)
			rounds = clamp_t(
				u32,
				sat_u32((double)rounds *
					clamp(SLICE / seconds, 0.5, 2.0)),
				LEAST_ROUNDS, MOST_ROUNDS);
	}
	return 0;
}

/* The worker's whole life. */
static int run(struct neu_hold_shared *shared, struct neu_err *err)
{
	@autoreleasepool {
		id<MTLDevice> device __free(objc) =
			MTLCreateSystemDefaultDevice();
		if (!device)
			return neu_fail(err, -EIO, "No Metal device available");

		id<MTLCommandQueue> queue __free(objc) =
			[device newCommandQueue];
		if (!queue)
			return neu_fail(err, -EIO, "No GPU hold queue");

		NSError *error = nil;
		id<MTLLibrary> library __free(objc) = [device
			newLibraryWithSource:@(source)
				     options:nil
				       error:&error];
		if (!library)
			return neu_fail(err, -EIO, "%s",
					neu_objc_describe(error));

		id<MTLFunction> kernel __free(objc) =
			[library newFunctionWithName:@"hold"];
		if (!kernel)
			return neu_fail(err, -EIO, "Missing GPU hold kernel");

		error = nil;
		id<MTLComputePipelineState> pipeline __free(objc) = [device
			newComputePipelineStateWithFunction:kernel
						      error:&error];
		if (!pipeline)
			return neu_fail(err, -EIO, "%s",
					neu_objc_describe(error));

		id<MTLBuffer> out __free(objc) = [device
			newBufferWithLength:THREADS * sizeof(float)
				    options:MTLResourceStorageModePrivate];
		if (!out)
			return neu_fail(err, -EIO,
					"GPU hold allocation failed");

		return fill(shared,
			    &(struct filler){ .queue = queue,
					      .pipeline = pipeline,
					      .out = out },
			    err);
	}
}

static void *work(void *arg)
{
	struct neu_err err;

	pthread_setname_np("gpu-clock-hold");
	if (run(arg, &err))
		pr_err("GPU clock hold stopped: %s", err.msg);
	return NULL;
}

int neu_hold_start(struct neu_hold *hold, struct neu_err *err)
{
	struct neu_hold_shared *shared = neu_zalloc(sizeof(*shared));
	int ret;

	*hold = (struct neu_hold){};
	pthread_mutex_init(&shared->mutex, NULL);
	pthread_cond_init(&shared->wake, NULL);
	shared->epoch = since(0);
	ret = pthread_create(&hold->thread, NULL, work, shared);
	if (ret) {
		pthread_cond_destroy(&shared->wake);
		pthread_mutex_destroy(&shared->mutex);
		free(shared);
		return neu_fail_os(err, ret, NULL);
	}
	hold->shared = shared;
	return 0;
}

void neu_hold_stop(struct neu_hold *hold)
{
	struct neu_hold_shared *shared = hold->shared;

	if (!shared)
		return;
	atomic_store_explicit(&shared->stop, true, memory_order_release);
	unpark(shared);
	pthread_join(hold->thread, NULL);
	pthread_cond_destroy(&shared->wake);
	pthread_mutex_destroy(&shared->mutex);
	free(shared);
	*hold = (struct neu_hold){};
}

void neu_hold_fill_for(struct neu_hold *hold, double seconds)
{
	struct neu_hold_shared *shared = hold->shared;
	double end;

	if (seconds <= 0.0) {
		neu_hold_pause(hold);
		return;
	}
	end = (double)since(shared->epoch) / 1e9 + seconds;
	atomic_store_explicit(&shared->until, sat_u64(end * 1e9),
			      memory_order_release);
	unpark(shared);
}

void neu_hold_pause(struct neu_hold *hold)
{
	atomic_store_explicit(&hold->shared->until, 0, memory_order_release);
}

struct neu_hold_stats neu_hold_stats(const struct neu_hold *hold)
{
	const struct neu_hold_shared *shared = hold->shared;

	return (struct neu_hold_stats){
		.slices = atomic_load_explicit(&shared->slices,
					       memory_order_relaxed),
		.busy_seconds =
			(double)atomic_load_explicit(&shared->busy_ns,
						     memory_order_relaxed) *
			1e-9,
	};
}
