/* Exercise the game and its shipped models without a display or swap chain. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "neu/base/crc32.h"
#include "neu/base/file.h"
#include "neu/renderer/practice.h"

static int load(struct neu_renderer *r, const char *light, struct neu_err *err)
{
	struct neu_plan plan = neu_scale_plan(NEU_TIER_MEDIUM);
	char weights[NEU_UPSCALE_NAME];
	char path[NEU_PATH];
	int ret;

	plan.upscaler = NEU_UPSCALER_LEARNED;
	ret = neu_renderer_load(r, light, plan, err);
	if (ret)
		return ret;
	printf("Vulkan on %s\n", neu_gpu_device_name(&r->gpu));
	neu_upscale_weights_file(weights, neu_plan_ratio(plan));
	ret = neu_path_join(path, NEU_ARENA, weights, err);
	if (!ret)
		ret = neu_renderer_load_upscaler(r, path, err);
	if (!ret)
		ret = neu_upscale_chain_use(neu_renderer_chain(r),
					    NEU_UPSCALER_LEARNED, err);
	if (!ret)
		ret = neu_renderer_load_frontline(
			r, NEU_ARENA "/frontline-07/map.neum", err);
	if (!ret)
		ret = neu_renderer_prepare_volume(
			r, NEU_ARENA "/frontline-volume-10/world.neuv", err);
	return ret;
}

static int read_frame(const struct neu_renderer *r, const char *mode,
		      const char *out, struct neu_err *err)
{
	enum { PIXELS = NEU_OUTPUT_WIDTH * NEU_OUTPUT_HEIGHT };
	u32 *frame __free(free) = neu_alloc_array(PIXELS, sizeof(*frame));
	u8 *rgb = (u8 *)frame;
	u32 counts[256] = {};
	int ret = neu_gpu_read(frame, &r->gpu, r->rgb, PIXELS * sizeof(*frame),
			       err);
	if (ret)
		return ret;
	for (u32 i = 0; i < PIXELS; i++) {
		const u32 pixel = frame[i];

		if (++counts[pixel >> 8 & 255] > PIXELS / 2)
			return neu_fail(
				err, -EIO,
				"%s produced a blank or incomplete frame",
				mode);
		for (u32 c = 0; c < 3; c++)
			rgb[i * 3 + c] = (u8)(pixel >> (c * 8));
	}
	printf("%s %ux%u RGB CRC32 %08x\n", mode, NEU_OUTPUT_WIDTH,
	       NEU_OUTPUT_HEIGHT, neu_crc32(rgb, PIXELS * 3));
	if (out) {
		FILE *file;
		char path[NEU_PATH];
		bool ok;

		ret = neu_path_join(path, out, mode, err);
		if (!ret)
			ret = neu_create_new_file(&file, path, err);
		if (ret)
			return ret;
		ok = fprintf(file, "P6\n%u %u\n255\n", NEU_OUTPUT_WIDTH,
			     NEU_OUTPUT_HEIGHT) > 0 &&
		     fwrite(rgb, 3, PIXELS, file) == PIXELS;
		if (fclose(file) || !ok)
			return neu_fail(err, -EIO, "Cannot write %s", path);
	}
	return 0;
}

static int render(const char *light, const char *out, struct neu_err *err)
{
	static const char *const names[] = { "shading.ppm", "radiance.ppm",
					     "plain.ppm" };
	struct neu_renderer r __cleanup(neu_renderer_destroy) = {};
	int ret = load(&r, light, err);

	for (u32 i = 0; !ret && i < ARRAY_SIZE(names); i++) {
		struct neu_arena game;

		neu_arena_battle(&game);
		neu_renderer_reset_scene(&r);
		ret = neu_renderer_use_volume(&r, i == 1, err);
		if (ret)
			return ret;
		neu_renderer_use_networks(&r, i != 2);
		for (u32 tick = 0; !ret && tick < 8; tick++) {
			const struct neu_command actions[2] = {
				{ .forward = 1, .turn = 400, .fire = tick == 4 },
				{}
			};

			neu_arena_step(&game, actions);
			ret = neu_renderer_render(NULL, &r, &game, 0.0F, err);
		}
		if (!ret)
			ret = read_frame(&r, names[i], out, err);
	}
	return ret;
}

int main(int argc, char **argv)
{
	const char *light = NEU_ARENA "/frontline-light-01/light.neul";
	const char *out = NULL;
	struct neu_err err;

	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--light") && i + 1 < argc)
			light = argv[++i];
		else if (!strcmp(argv[i], "--output") && i + 1 < argc)
			out = argv[++i];
		else {
			fprintf(stderr,
				"usage: neu_vulkan [--light light.neul] [--output directory]\n");
			return 2;
		}
	}
	if ((out && neu_create_dirs(out, &err)) || render(light, out, &err)) {
		fprintf(stderr, "%s\n", err.msg);
		return 1;
	}
	return 0;
}
