/* What only Metal can say: about a broken shader, and about the device. */
#include "neu/gpu/gpu.h"

#include "neu/base/text.h"
#include "neu/gpu/metal/profile.h"
#include "test.h"

NEU_TEST(compile_reports_shader_errors)
{
	static const enum neu_kernel broken[] = { NEU_KERNEL_broken };
	static const char text[] = "kernel void broken( {";
	struct neu_gpu gpu;
	struct neu_err err;

	CHECK_NE(neu_gpu_compile(&gpu, neu_bytes(text, sizeof(text) - 1),
				 broken, ARRAY_SIZE(broken), &err),
		 0);
	CHECK(neu_str_starts(err.msg, "Metal compilation failed: "));
	CHECK(!gpu.device && !gpu.library && !gpu.pipes[NEU_KERNEL_broken]);
}

NEU_TEST(probe_reports_the_device_on_the_scale_ladder)
{
	static const char text[] = "kernel void fill() {}";
	struct neu_device device;
	struct neu_gpu gpu;
	struct neu_err err;

	CHECK_OK(neu_gpu_compile(&gpu, neu_bytes(text, sizeof(text) - 1), NULL,
				 0, &err),
		 &err);
	neu_profile_probe(&device, gpu.device);
	CHECK_GT(device.memory, 0);
#if defined(__aarch64__)
	/* Every Apple silicon Mac is Apple7 (M1) or later. */
	CHECK_GE(device.generation, 7);
	CHECK(!device.low_power);
#endif
	neu_gpu_destroy(&gpu);
}
