/*
 * Prints every Metal text that the engine compiles, for tools/wgsl.py.
 *
 *	metal_text <folder>
 *
 * It links the renderer and asks it for the text of each tier, so what goes to
 * WebGPU is always what goes to Metal. The build runs it.
 */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "neu/base/err.h"
#include "neu/base/mem.h"
#include "neu/gpu/embedded.h"
#include "neu/renderer/practice.h"
#include "neu/scale/scale.h"

/* The clock hold keeps its short text to itself. */
#ifdef NEU_HOLD_SOURCE
#include NEU_HOLD_SOURCE
#endif

static int print(const char *folder, const char *name, struct neu_bytes text)
{
	char path[1024];
	FILE *file;
	bool whole;

	if (snprintf(path, sizeof(path), "%s/%s.metal", folder, name) >=
	    (int)sizeof(path))
		return -ENAMETOOLONG;
	file = fopen(path, "wb");
	if (!file)
		return -errno;
	whole = fwrite(text.data, 1, text.len, file) == text.len;
	if (fclose(file) || !whole)
		return -EIO;
	return 0;
}

static int print_tier(const char *folder, const char *name, enum neu_tier tier)
{
	const struct neu_plan plan = neu_scale_plan(tier);
	char *text __free(free) =
		neu_practice_shader_source(plan.world, neu_plan_frame(plan));

	return print(folder, name, neu_bytes(text, strlen(text)));
}

int main(int argc, char **argv)
{
	static const char *const tiers[NEU_TIERS] = {
		[NEU_TIER_MINIMUM] = "minimum",
		[NEU_TIER_LOW] = "low",
		[NEU_TIER_MEDIUM] = "medium",
		[NEU_TIER_HIGH] = "high",
	};
	int ret = 0;
	int tier;

	if (argc != 2) {
		fprintf(stderr, "usage: metal_text <folder>\n");
		return 2;
	}
	for (tier = 0; tier < NEU_TIERS && !ret; tier++)
		ret = print_tier(argv[1], tiers[tier], (enum neu_tier)tier);
#ifdef NEU_HOLD_SOURCE
	if (!ret)
		ret = print(argv[1], "present", neu_embedded_present_metal());
	if (!ret)
		ret = print(argv[1], "hold", neu_bytes(source, strlen(source)));
#endif
	if (ret)
		fprintf(stderr, "metal_text: %s\n", strerror(-ret));
	return ret ? 1 : 0;
}
