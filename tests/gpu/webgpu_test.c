/*
 * What the WebGPU backend does behind the GPU layer: the table of bind groups,
 * the ring of arguments, frames that are still pending, and Dawn's errors.
 */
#if defined(__APPLE__)
#include <mach/mach.h>
#else
#include <dirent.h>
#endif

#include "shaders.h"

#include "neu/gpu/webgpu/device.h"
#include "test.h"

static void open_gpu(struct neu_gpu *gpu)
{
	static const enum neu_kernel both[] = { NEU_KERNEL_scale,
						NEU_KERNEL_fill };
	struct neu_err err;

	CHECK_OK(neu_gpu_compile(gpu, neu_embedded_numbers_metal(), both,
				 ARRAY_SIZE(both), &err),
		 &err);
}

static void scale(const struct neu_gpu *gpu, neu_compute_t enc, u32 from,
		  u32 to, s32 by)
{
	neu_gpu_run(gpu, enc, NEU_KERNEL_scale, NEU_BUFFERS(from, to),
		    NEU_ARGS(64, by), 64, 1, 1);
}

/* The second number of @id. */
static float second(const struct neu_gpu *gpu, u32 id)
{
	struct neu_err err;
	float seen[2];

	CHECK_OK(neu_gpu_read(seen, gpu, id, sizeof(seen), &err), &err);
	return seen[1];
}

/* A buffer of 64 numbers, each @value. */
static u32 numbers(struct neu_gpu *gpu, float value)
{
	struct neu_err err;
	float in[64];
	u32 id, i;

	for (i = 0; i < ARRAY_SIZE(in); i++)
		in[i] = value;
	CHECK_OK(neu_gpu_alloc(&id, gpu, sizeof(in), &err), &err);
	neu_gpu_write(gpu, id, in, sizeof(in));
	return id;
}

NEU_TEST(frames_repeat_their_bind_groups_and_reuse_the_arguments)
{
	/* Together they pass more bytes than the ring has. */
	enum { FRAMES = 200, RUNS = 32 };
	struct neu_pass pass;
	struct neu_gpu gpu;
	struct neu_err err;
	double span[2];
	u32 from, to, i, k;
	u64 made;

	open_gpu(&gpu);
	from = numbers(&gpu, 1.0F);
	to = numbers(&gpu, 0.0F);
	static_assert(FRAMES * RUNS * NEU_OFFSET_STEP > NEU_WEBGPU_ARGUMENTS,
		      "the ring starts again");
	for (i = 0; i < FRAMES; i++) {
		CHECK_OK(neu_gpu_begin(&pass, &gpu, &err), &err);
		for (k = 0; k < RUNS; k++)
			scale(&gpu, pass.enc, from, to, (s32)(i + k));
		neu_compute_end(pass.enc);
		neu_cmd_commit(pass.cmd);
		CHECK_OK(neu_cmd_drain(span, pass.cmd, &pass.cmd, &err), &err);
		if (!i)
			made = gpu.session->groups.made;
	}
	/* One of buffers and one of uniforms, for all frames. */
	CHECK_EQ(made, 2);
	CHECK_EQ(gpu.session->groups.made, made);
	CHECK_EQ(second(&gpu, to), (float)(FRAMES - 1 + RUNS - 1));
	neu_gpu_destroy(&gpu);
}

NEU_TEST(a_full_table_of_bind_groups_starts_again)
{
	enum { BUFFERS = 34 };
	u32 from[BUFFERS], to[BUFFERS];
	struct neu_pass pass;
	struct neu_gpu gpu;
	struct neu_err err;
	u32 i, k;

	static_assert(BUFFERS * BUFFERS > NEU_WEBGPU_BIND_GROUPS,
		      "more pairs than places");
	open_gpu(&gpu);
	for (i = 0; i < BUFFERS; i++) {
		from[i] = numbers(&gpu, (float)i);
		to[i] = numbers(&gpu, 0.0F);
	}
	CHECK_OK(neu_gpu_begin(&pass, &gpu, &err), &err);
	for (i = 0; i < BUFFERS; i++)
		for (k = 0; k < BUFFERS; k++)
			scale(&gpu, pass.enc, from[i], to[k], (s32)k);
	CHECK_OK(neu_gpu_finish(NULL, pass.cmd, pass.enc, &err), &err);
	CHECK_GT(gpu.session->groups.made, NEU_WEBGPU_BIND_GROUPS);
	CHECK_LT(gpu.session->groups.nr, NEU_WEBGPU_BIND_GROUPS);
	for (k = 0; k < BUFFERS; k++)
		CHECK_EQ(second(&gpu, to[k]), (float)((BUFFERS - 1) * k));
	neu_gpu_destroy(&gpu);
}

NEU_TEST(arguments_last_while_another_list_is_committed)
{
	struct neu_pass outer, inner;
	struct neu_gpu gpu;
	struct neu_err err;
	u32 one, first, last, between;

	open_gpu(&gpu);
	one = numbers(&gpu, 1.0F);
	first = numbers(&gpu, 0.0F);
	between = numbers(&gpu, 0.0F);
	last = numbers(&gpu, 0.0F);
	CHECK_OK(neu_gpu_begin(&outer, &gpu, &err), &err);
	scale(&gpu, outer.enc, one, first, 3);
	CHECK_OK(neu_gpu_begin(&inner, &gpu, &err), &err);
	scale(&gpu, inner.enc, one, between, 5);
	CHECK_OK(neu_gpu_finish(NULL, inner.cmd, inner.enc, &err), &err);
	scale(&gpu, outer.enc, one, last, 7);
	CHECK_OK(neu_gpu_finish(NULL, outer.cmd, outer.enc, &err), &err);
	CHECK_EQ(second(&gpu, first), 3.0F);
	CHECK_EQ(second(&gpu, between), 5.0F);
	CHECK_EQ(second(&gpu, last), 7.0F);
	neu_gpu_destroy(&gpu);
}

NEU_TEST(runs_that_wait_go_as_one_dispatch)
{
	/* One more than a dispatch of the kernel has. */
	enum { RUNS = 4 };
	static const enum neu_kernel both[] = { NEU_KERNEL_scale,
						NEU_KERNEL_fill };
	const struct neu_webgpu_batch *batch;
	struct neu_pass inner;
	struct neu_gpu gpu;
	struct neu_err err;
	s32 seen[RUNS * 8];
	neu_compute_t enc;
	neu_cmd_t cmd;
	u32 id;
	s32 i;

	CHECK_OK(neu_gpu_compile(&gpu, neu_embedded_runs_metal(), both,
				 ARRAY_SIZE(both), &err),
		 &err);
	CHECK_OK(neu_gpu_alloc(&id, &gpu, sizeof(seen), &err), &err);
	CHECK_OK(neu_gpu_command(&cmd, &gpu, &err), &err);
	enc = neu_compute_begin_parallel(cmd);
	batch = &enc->batches[0];
	neu_compute_buffer(enc, 4, neu_gpu_buffer(&gpu, id), 0);
	for (i = 0; i < RUNS; i++) {
		neu_gpu_run(&gpu, enc, NEU_KERNEL_scale, NULL, 0,
			    NEU_ARGS(i, 50 * i), 4, 2, 1);
		CHECK_EQ(batch->nr, i % 3 + 1);
		/* It sends all arguments that are there so far. */
		CHECK_OK(neu_gpu_begin(&inner, &gpu, &err), &err);
		CHECK_OK(neu_gpu_finish(NULL, inner.cmd, inner.enc, &err),
			 &err);
	}
	CHECK_OK(neu_gpu_finish(NULL, cmd, enc, &err), &err);
	CHECK(!batch->program);
	CHECK_OK(neu_gpu_read(seen, &gpu, id, sizeof(seen), &err), &err);
	for (i = 0; i < RUNS * 8; i++)
		CHECK_EQ(seen[i], 100 * (i / 8) + i % 8);
	neu_gpu_destroy(&gpu);
}

/* Commit work that takes the GPU a while, and do not wait for it. */
static void commit_slow_frame(const struct neu_gpu *gpu, u32 big, u32 from,
			      u32 to)
{
	enum { ROUNDS = 64 };
	struct neu_pass pass;
	struct neu_err err;
	double span[2];
	u32 i;

	CHECK_OK(neu_gpu_begin(&pass, gpu, &err), &err);
	for (i = 0; i < ROUNDS; i++)
		neu_gpu_run(gpu, pass.enc, NEU_KERNEL_fill, NEU_BUFFERS(big),
			    NEU_ARGS(), 64, neu_gpu_len(gpu, big) / 256, 1);
	scale(gpu, pass.enc, from, to, 2);
	neu_compute_end(pass.enc);
	neu_cmd_commit(pass.cmd);
	CHECK_OK(neu_cmd_drain(span, pass.cmd, &pass.cmd, &err), &err);
}

NEU_TEST(a_drained_frame_keeps_what_it_uses)
{
	enum { BYTES = 1 << 22, FRAMES = 6 };
	const float later[64] = { [1] = 8.0F };
	struct neu_gpu gpu;
	struct neu_err err;
	u32 from, to, big, i, k;
	size_t mark;

	open_gpu(&gpu);
	from = numbers(&gpu, 3.0F);
	to = numbers(&gpu, 0.0F);
	mark = neu_gpu_mark(&gpu);
	CHECK_OK(neu_gpu_alloc(&big, &gpu, BYTES, &err), &err);
	commit_slow_frame(&gpu, big, from, to);
	/* The frame reads what was there when it was committed. */
	neu_gpu_write(&gpu, from, later, sizeof(later));
	neu_gpu_drop(&gpu, mark);
	CHECK_EQ(second(&gpu, to), 6.0F);
	CHECK_OK(neu_gpu_alloc(&big, &gpu, BYTES, &err), &err);
	for (i = 0; i < FRAMES; i++) {
		commit_slow_frame(&gpu, big, from, to);
		for (k = 0; k < NEU_WEBGPU_LISTS; k++)
			CHECK(gpu.session->lists[k].state != NEU_LIST_PENDING);
	}
	neu_gpu_destroy(&gpu);
}

NEU_TEST(dawns_errors_are_told)
{
	static const char broken[] = "fn main() { return 1; }";
	struct neu_webgpu_device *device;
	struct neu_pass pass;
	struct neu_gpu gpu;
	struct neu_err err;
	WGPUShaderModule module;
	neu_cmd_t cmd;
	u32 id;

	open_gpu(&gpu);
	device = gpu.session->device;
	id = numbers(&gpu, 1.0F);
	/* One dispatch may not write what it also reads. */
	CHECK_OK(neu_gpu_begin(&pass, &gpu, &err), &err);
	scale(&gpu, pass.enc, id, id, 1);
	CHECK_EQ(neu_gpu_finish(NULL, pass.cmd, pass.enc, &err), -EIO);
	CHECK(strstr(err.msg, "GPU submission failed: Dawn: "));
	/* It was told once, and what follows works. */
	CHECK_EQ(second(&gpu, id), 1.0F);
	module = neu_webgpu_module(device, "broken",
				   neu_bytes(broken, sizeof(broken) - 1));
	CHECK_EQ(neu_webgpu_made(device, "A shader", &err), -EIO);
	CHECK(strstr(err.msg, "A shader failed: Dawn: "));
	CHECK(strstr(err.msg, "return"));
	wgpuShaderModuleRelease(module);
	/* A list that is given up on the way is not in the way. */
	CHECK_OK(neu_gpu_command(&cmd, &gpu, &err), &err);
	neu_gpu_destroy(&gpu);
}

NEU_TEST(a_lost_gpu_fails_every_call)
{
	struct neu_pass pass;
	struct neu_gpu gpu;
	struct neu_err err;
	double span[2];
	neu_cmd_t cmd;
	float seen;
	u32 id, i;

	open_gpu(&gpu);
	id = numbers(&gpu, 1.0F);
	CHECK_OK(neu_gpu_begin(&pass, &gpu, &err), &err);
	neu_gpu_run(&gpu, pass.enc, NEU_KERNEL_fill, NEU_BUFFERS(id),
		    NEU_ARGS(), 64, 1, 1);
	wgpuDeviceForceLoss(gpu.session->device->device,
			    WGPUDeviceLostReason_Unknown,
			    neu_webgpu_text("unplugged"));
	neu_compute_end(pass.enc);
	neu_cmd_commit(pass.cmd);
	CHECK_EQ(neu_cmd_drain(span, pass.cmd, &pass.cmd, &err), -EIO);
	CHECK(strstr(err.msg, "Dawn lost the GPU: unplugged"));
	CHECK(neu_cmd_failure(pass.cmd));
	for (i = 0; i < 2; i++) {
		CHECK_EQ(neu_gpu_command(&cmd, &gpu, &err), -EIO);
		CHECK(strstr(err.msg, "unplugged"));
		CHECK_EQ(neu_gpu_wait(NULL, pass.cmd, &err), -EIO);
		CHECK_EQ(neu_gpu_read(&seen, &gpu, id, sizeof(seen), &err),
			 -EIO);
		CHECK_EQ(neu_gpu_alloc(&id, &gpu, 64, &err), -EIO);
	}
	neu_gpu_destroy(&gpu);
}

/* How many threads this process has. A device of Dawn has some of its own. */
static u32 count_threads(void)
{
#if defined(__APPLE__)
	mach_msg_type_number_t nr;
	thread_act_array_t threads;
	u32 i;

	CHECK_EQ(task_threads(mach_task_self(), &threads, &nr), KERN_SUCCESS);
	for (i = 0; i < nr; i++)
		mach_port_deallocate(mach_task_self(), threads[i]);
	vm_deallocate(mach_task_self(), (vm_address_t)threads,
		      nr * sizeof(*threads));
	return nr;
#else
	DIR *tasks = opendir("/proc/self/task");
	struct dirent *entry;
	u32 nr = 0;

	CHECK(tasks);
	while ((entry = readdir(tasks)))
		nr += entry->d_name[0] != '.';
	closedir(tasks);
	return nr;
#endif
}

NEU_TEST(the_device_goes_with_its_last_session)
{
	/* So much that Dawn does not wait for a frame to send it. */
	enum { SESSIONS = 12, LARGE = 48 << 20 };
	u8 *zeros __free(free) = neu_zalloc(LARGE);
	const struct neu_texture_desc desc = {
		.what = "Grey",
		.format = NEU_FORMAT_RGBA8,
		.use = NEU_USE_SAMPLE,
		.levels = 1,
		.width = 1,
		.height = 1,
	};
	static const u8 grey[4] = { 128, 128, 128, 255 };
	neu_texture_t texture;
	struct neu_gpu gpu;
	struct neu_err err;
	u32 before = 0;
	u32 id, i;

	for (i = 0; i < SESSIONS; i++) {
		open_gpu(&gpu);
		if (i % 2) {
			CHECK_OK(neu_gpu_alloc(&id, &gpu, LARGE, &err), &err);
			neu_gpu_write(&gpu, id, zeros, LARGE);
		} else {
			CHECK_OK(neu_texture_create(&texture, &gpu, &desc,
						    &err),
				 &err);
			CHECK_OK(neu_texture_fill(texture, &gpu, NULL, &desc, 1,
						  neu_bytes(grey, sizeof(grey)),
						  &err),
				 &err);
			neu_texture_release(texture);
		}
		neu_gpu_destroy(&gpu);
		if (!i)
			before = count_threads();
	}
	/* The system may start one or two for itself. */
	CHECK_LT(count_threads(), before + SESSIONS / 3);
}

NEU_TEST(a_text_without_modules_is_refused)
{
	static const char text[] = "kernel void fill() {}";
	struct neu_gpu gpu;
	struct neu_err err;

	CHECK_EQ(neu_gpu_compile(&gpu, neu_bytes(text, sizeof(text) - 1), NULL,
				 0, &err),
		 -EIO);
	CHECK_STREQ(err.msg,
		    "No WGSL was built from this shader text of 21 bytes");
	neu_gpu_destroy(&gpu);
}

NEU_TEST(the_inspector_sees_the_first_pending_error_until_consumed)
{
	struct neu_webgpu_device device = { .lock = PTHREAD_MUTEX_INITIALIZER };
	struct neu_webgpu_session session = { .device = &device };
	struct neu_webgpu_list list = { .session = &session };
	struct neu_err err;

	CHECK(!neu_cmd_failure(&list));
	neu_webgpu_report(&device, "first", neu_webgpu_text("a"));
	neu_webgpu_report(&device, "second", neu_webgpu_text("b"));
	CHECK_STREQ(neu_cmd_failure(&list), "first: a");
	CHECK_EQ(neu_webgpu_check(&device, "draw", &err), -EIO);
	CHECK_STREQ(err.msg, "draw failed: first: a (and more)");
	CHECK(!neu_cmd_failure(&list));
	CHECK_OK(neu_webgpu_check(&device, "draw", &err), &err);
	CHECK_EQ(pthread_mutex_destroy(&device.lock), 0);
}
