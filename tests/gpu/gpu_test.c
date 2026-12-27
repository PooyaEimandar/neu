/* The GPU layer on a real device: compile, allocate, dispatch and read back. */
#include "shaders.h"

#include <stdlib.h>
#include <unistd.h>

#include "neu/base/file.h"
#include "neu/base/text.h"
#include "test.h"

enum { COUNT = 1000 };

/* A device with the kernel "fill" alone. */
static void open_filler(struct neu_gpu *gpu)
{
	static const enum neu_kernel fill[] = { NEU_KERNEL_fill };
	struct neu_err err;

	CHECK_OK(neu_gpu_compile(gpu, neu_embedded_numbers_metal(), fill,
				 ARRAY_SIZE(fill), &err),
		 &err);
}

NEU_TEST(dispatch_binds_buffers_then_inline_arguments)
{
	static const enum neu_kernel both[] = { NEU_KERNEL_scale,
						NEU_KERNEL_fill };
	struct neu_pass pass;
	struct neu_gpu gpu;
	struct neu_err err;
	float in[COUNT];
	float out[COUNT];
	double seconds;
	u32 pair[2];
	size_t i;

	CHECK_OK(neu_gpu_compile(&gpu, neu_embedded_numbers_metal(), both,
				 ARRAY_SIZE(both), &err),
		 &err);
	CHECK(neu_gpu_device_name(&gpu)[0] != '\0');
	CHECK_OK(neu_gpu_pool(pair, 2, &gpu, COUNT * sizeof(float), &err),
		 &err);
	CHECK_EQ(neu_gpu_len(&gpu, pair[0]), COUNT * sizeof(float));
	for (i = 0; i < COUNT; i++)
		in[i] = (float)i * 0.5F;
	neu_gpu_write(&gpu, pair[0], in, sizeof(in));
	CHECK_OK(neu_gpu_begin(&pass, &gpu, &err), &err);
	neu_gpu_run(&gpu, pass.enc, NEU_KERNEL_scale,
		    NEU_BUFFERS(pair[0], pair[1]), NEU_ARGS(COUNT, 4), 64,
		    DIV_ROUND_UP(COUNT, 64), 1);
	CHECK_OK(neu_gpu_finish(&seconds, pass.cmd, pass.enc, &err), &err);
	CHECK_GE(seconds, 0.0);
	CHECK_OK(neu_gpu_read(out, &gpu, pair[1], sizeof(out), &err), &err);
	for (i = 0; i < COUNT; i++)
		CHECK_EQ(out[i], (float)i * 2.0F);
	neu_gpu_destroy(&gpu);
}

NEU_TEST(new_buffers_are_zeroed_and_temporary_ones_are_dropped)
{
	struct neu_pass pass;
	struct neu_gpu gpu;
	struct neu_err err;
	u32 kept, temporary, next;
	s32 seen[64];
	size_t mark, i;

	open_filler(&gpu);
	CHECK_OK(neu_gpu_alloc(&kept, &gpu, 64, &err), &err);
	CHECK_EQ(neu_gpu_len(&gpu, kept), 64);
	CHECK_OK(neu_gpu_read(seen, &gpu, kept, 64, &err), &err);
	for (i = 0; i < 64 / sizeof(*seen); i++)
		CHECK_EQ(seen[i], 0);
	mark = neu_gpu_mark(&gpu);
	CHECK_OK(neu_gpu_alloc(&temporary, &gpu, 256, &err), &err);
	CHECK_OK(neu_gpu_begin(&pass, &gpu, &err), &err);
	neu_gpu_run(&gpu, pass.enc, NEU_KERNEL_fill, NEU_BUFFERS(temporary),
		    NEU_ARGS(), 64, 1, 1);
	CHECK_OK(neu_gpu_finish(NULL, pass.cmd, pass.enc, &err), &err);
	CHECK_OK(neu_gpu_read(seen, &gpu, temporary, sizeof(seen), &err), &err);
	CHECK_EQ(seen[63], 189);
	neu_gpu_drop(&gpu, mark);
	/*
	 * The table is back to one buffer, so the next one reuses the dropped
	 * index.
	 */
	CHECK_OK(neu_gpu_alloc(&next, &gpu, 8, &err), &err);
	CHECK_EQ(next, temporary);
	CHECK_EQ(neu_gpu_len(&gpu, temporary), 8);
	neu_gpu_destroy(&gpu);
}

NEU_TEST(write_fills_the_start_of_a_buffer)
{
	static const s32 first[] = { 7, -7, 1 << 30 };
	static const s32 last[] = { 9 };
	static const u16 halfs[] = { 1, 2, 3 };
	struct neu_gpu gpu;
	struct neu_err err;
	s32 seen[5];
	u32 other, odd, id;

	open_filler(&gpu);
	CHECK_OK(neu_gpu_alloc(&other, &gpu, sizeof(seen), &err), &err);
	CHECK_OK(neu_gpu_alloc(&id, &gpu, sizeof(seen), &err), &err);
	neu_gpu_write(&gpu, id, first, sizeof(first));
	CHECK_OK(neu_gpu_read(seen, &gpu, id, sizeof(seen), &err), &err);
	CHECK_MEMEQ(seen, first, sizeof(first));
	CHECK_EQ(seen[3], 0);
	CHECK_EQ(seen[4], 0);
	/* What is behind the bytes stays. */
	neu_gpu_write(&gpu, id, last, sizeof(last));
	neu_gpu_write(&gpu, id, last, 0);
	CHECK_OK(neu_gpu_read(seen, &gpu, id, sizeof(seen), &err), &err);
	CHECK_EQ(seen[0], 9);
	CHECK_MEMEQ(seen + 1, first + 1, sizeof(first) - sizeof(first[0]));
	/* No other buffer was written. */
	CHECK_OK(neu_gpu_read(seen, &gpu, other, sizeof(seen), &err), &err);
	CHECK_EQ(seen[0], 0);
	/* One that is no whole number of words is written as a whole. */
	CHECK_OK(neu_gpu_alloc(&odd, &gpu, sizeof(halfs), &err), &err);
	CHECK_EQ(neu_gpu_len(&gpu, odd), sizeof(halfs));
	neu_gpu_write(&gpu, odd, halfs, sizeof(halfs));
	CHECK_OK(neu_gpu_read(seen, &gpu, odd, sizeof(*seen), &err), &err);
	CHECK_MEMEQ(seen, halfs, sizeof(*seen));
	neu_gpu_destroy(&gpu);
}

NEU_TEST(read_waits_for_what_was_committed)
{
	/* More work than the CPU needs to ask for the result. */
	enum { WORDS = 1 << 20, ROUNDS = 64 };
	struct neu_pass pass;
	struct neu_gpu gpu;
	struct neu_err err;
	s32 seen[2] = { -1, -1 };
	u32 big, small;
	size_t i;

	open_filler(&gpu);
	CHECK_OK(neu_gpu_alloc(&big, &gpu, WORDS * sizeof(s32), &err), &err);
	CHECK_OK(neu_gpu_alloc(&small, &gpu, 64 * sizeof(s32), &err), &err);
	CHECK_OK(neu_gpu_begin(&pass, &gpu, &err), &err);
	for (i = 0; i < ROUNDS; i++)
		neu_gpu_run(&gpu, pass.enc, NEU_KERNEL_fill, NEU_BUFFERS(big),
			    NEU_ARGS(), 64, WORDS / 64, 1);
	neu_gpu_run(&gpu, pass.enc, NEU_KERNEL_fill, NEU_BUFFERS(small),
		    NEU_ARGS(), 64, 1, 1);
	neu_compute_end(pass.enc);
	neu_cmd_commit(pass.cmd);
	CHECK_OK(neu_gpu_read(seen, &gpu, small, sizeof(seen), &err), &err);
	CHECK_EQ(seen[0], 0);
	CHECK_EQ(seen[1], 3);
	neu_gpu_destroy(&gpu);
}

/*
 * The runs of a pass whose dispatches may run at once, in turns of two kernels.
 * Halfway something changes that a run shares with those before it.
 */
NEU_TEST(each_run_of_a_parallel_pass_has_its_arguments)
{
	enum { RUNS = 7, EACH = 8 };
	static const enum neu_kernel both[] = { NEU_KERNEL_scale,
						NEU_KERNEL_fill };
	static const s32 shared[2][4] = { { 1, 2, 3, 4 }, { 50, 60, 70, 80 } };
	s32 seen[RUNS * EACH];
	neu_compute_t enc;
	struct neu_gpu gpu;
	struct neu_err err;
	neu_cmd_t cmd;
	u32 filled, scaled;
	s32 i;

	CHECK_OK(neu_gpu_compile(&gpu, neu_embedded_runs_metal(), both,
				 ARRAY_SIZE(both), &err),
		 &err);
	CHECK_OK(neu_gpu_alloc(&filled, &gpu, sizeof(seen), &err), &err);
	CHECK_OK(neu_gpu_alloc(&scaled, &gpu, sizeof(seen), &err), &err);
	CHECK_OK(neu_gpu_command(&cmd, &gpu, &err), &err);
	enc = neu_compute_begin_parallel(cmd);
	for (i = 0; i < RUNS; i++) {
		const s32 args[] = { i, 100 * i };

		if (i % 5 == 0)
			neu_compute_bytes(enc, 1, shared[i / 5],
					  sizeof(shared[0]));
		neu_compute_bytes(enc, 2, args, sizeof(args));
		neu_compute_buffer(enc, 4, neu_gpu_buffer(&gpu, scaled), 0);
		neu_compute_buffer(enc, 0, neu_gpu_buffer(&gpu, filled), 0);
		neu_gpu_run(&gpu, enc, NEU_KERNEL_fill, NULL, 0, NEU_ARGS(), 4,
			    2, 1);
		neu_gpu_run(&gpu, enc, NEU_KERNEL_scale, NULL, 0,
			    NEU_ARGS(i, i), 4, 2, 1);
	}
	CHECK_OK(neu_gpu_finish(NULL, cmd, enc, &err), &err);
	CHECK_OK(neu_gpu_read(seen, &gpu, filled, sizeof(seen), &err), &err);
	for (i = 0; i < RUNS * EACH; i++)
		CHECK_EQ(seen[i],
			 shared[i / EACH / 5][i % 4] + 100 * (i / EACH));
	CHECK_OK(neu_gpu_read(seen, &gpu, scaled, sizeof(seen), &err), &err);
	for (i = 0; i < RUNS * EACH; i++)
		CHECK_EQ(seen[i], 2 * (i / EACH) + i % EACH);
	neu_gpu_destroy(&gpu);
}

NEU_TEST(compile_names_a_missing_kernel)
{
	static const enum neu_kernel absent[] = { NEU_KERNEL_fill,
						  NEU_KERNEL_absent };
	struct neu_gpu gpu;
	struct neu_err err;

	CHECK_EQ(neu_gpu_compile(&gpu, neu_embedded_numbers_metal(), absent,
				 ARRAY_SIZE(absent), &err),
		 -EIO);
	CHECK(neu_str_starts(err.msg, "Missing "));
	CHECK(strstr(err.msg, " kernel absent"));
	/*
	 * A failure leaves nothing to release, and releasing nothing is fine.
	 */
	CHECK_EQ(gpu.nr_slots, 0);
	neu_gpu_destroy(&gpu);
	neu_gpu_destroy(&gpu);
}

NEU_TEST(load_requires_the_exact_length)
{
	static const u8 payload[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
	char expected[NEU_PATH + 32];
	char path[NEU_PATH];
	u8 seen[sizeof(payload)];
	struct neu_gpu gpu;
	struct neu_err err;
	u32 id;

	open_filler(&gpu);
	neu_scnprintf(path, sizeof(path), "%s/neu-gpu-test-%d.bin",
		      getenv("TMPDIR") ?: "/tmp", getpid());
	CHECK_OK(neu_write_file(path, payload, sizeof(payload), &err), &err);
	CHECK_OK(neu_gpu_load(&id, &gpu, path, sizeof(payload), &err), &err);
	CHECK_OK(neu_gpu_read(seen, &gpu, id, sizeof(seen), &err), &err);
	CHECK_MEMEQ(seen, payload, sizeof(payload));
	CHECK_EQ(neu_gpu_load(&id, &gpu, path, 7, &err), -EBADMSG);
	neu_scnprintf(expected, sizeof(expected), "Expected 7 bytes in %s",
		      path);
	CHECK_STREQ(err.msg, expected);
	CHECK_OK(neu_remove_file(path, &err), &err);
	CHECK_EQ(neu_gpu_load(&id, &gpu, path, 8, &err), -ENOENT);
	neu_gpu_destroy(&gpu);
}
