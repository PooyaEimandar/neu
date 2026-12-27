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
	/* A virtual Mac can expose an older GPU family than its host CPU
	 * suggests. Check the reported capabilities against Metal itself. */
	CHECK_EQ(device.low_power, (bool)gpu.device.lowPower);
	CHECK_EQ(device.memory, gpu.device.recommendedMaxWorkingSetSize);
	CHECK_LE(device.generation, 11);
	if (device.generation)
		CHECK([gpu.device supportsFamily:MTLGPUFamilyApple1 +
						 device.generation - 1]);
	if (device.generation < 11)
		CHECK(![gpu.device
			supportsFamily:MTLGPUFamilyApple1 + device.generation]);
	neu_gpu_destroy(&gpu);
}
