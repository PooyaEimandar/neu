#include "neu/gpu/metal/profile.h"

/* The families are numbered in order: MTLGPUFamilyApple1 + 10 is Apple11. */
#define NEWEST 11

void neu_profile_probe(struct neu_device *out, mtl_device_t device)
{
	u32 generation = NEWEST;

	while (generation > 0 &&
	       ![device supportsFamily:MTLGPUFamilyApple1 + generation - 1])
		generation--;
	*out = (struct neu_device){
		.generation = generation,
		.memory = device.recommendedMaxWorkingSetSize,
		.low_power = device.lowPower,
	};
}
