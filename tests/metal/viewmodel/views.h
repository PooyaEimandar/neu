/*
 * What the tests that draw whole frames share: a renderer of the trained
 * models, still scenes, and frames written below the folder of captures. They
 * need an Apple GPU, the Hybrid weights, the Frontline map and the Neural
 * Radiance field.
 */
#ifndef NEU_TESTS_METAL_VIEWMODEL_VIEWS_H
#define NEU_TESTS_METAL_VIEWMODEL_VIEWS_H

#include <stdarg.h>
#include <stdlib.h>

#include "neu/base/file.h"
#include "neu/base/text.h"
#include "neu/renderer/practice.h"
#include "neu/scale/scale.h"
#include "neu/world/arena/elimination.h"
#include "test.h"

/* A path below the arena's folder of trained models and captures. */
static inline __printf(2, 3) void views_path(char out[NEU_PATH],
					     const char *fmt, ...)
{
	char arena[NEU_PATH];
	char name[NEU_PATH];
	struct neu_err err;
	va_list args;

	va_start(args, fmt);
	neu_vscnprintf(name, sizeof(name), fmt, args);
	va_end(args);
	CHECK_OK(neu_path_join(arena, neu_test_local_dir(), "arena", &err),
		 &err);
	CHECK_OK(neu_path_join(out, arena, name, &err), &err);
}

/*
 * A new folder for frames: "<folder>/<name>" with the name from the environment
 * variable @variable, or @fallback.
 */
static inline void views_folder(char out[NEU_PATH], const char *folder,
				const char *variable, const char *fallback)
{
	const char *name = getenv(variable);
	struct neu_err err;

	views_path(out, "%s/%s", folder, name ? name : fallback);
	CHECK_OK(neu_create_dirs(out, &err), &err);
}

/* Write @data as the file @fmt of the folder @dir. */
static inline __printf(3, 4) void views_write(const char *dir,
					      struct neu_bytes data,
					      const char *fmt, ...)
{
	char path[NEU_PATH];
	char name[NEU_PATH];
	struct neu_err err;
	va_list args;

	va_start(args, fmt);
	neu_vscnprintf(name, sizeof(name), fmt, args);
	va_end(args);
	CHECK_OK(neu_path_join(path, dir, name, &err), &err);
	CHECK_OK(neu_write_file(path, data.data, data.len, &err), &err);
}

/* A number from the environment, or @fallback. */
static inline size_t views_env(const char *name, size_t fallback)
{
	const char *text = getenv(name);

	return text ? (size_t)strtoul(text, NULL, 10) : fallback;
}

static inline void views_load(struct neu_renderer *renderer, enum neu_tier tier)
{
	char path[NEU_PATH];
	struct neu_err err;

	views_path(path, "frontline-light-01/light.neul");
	CHECK_OK(neu_renderer_load(renderer, path, neu_scale_plan(tier), &err),
		 &err);
}

/* Draw with Neural Radiance from now on. */
static inline void views_use_volume(struct neu_renderer *renderer)
{
	char path[NEU_PATH];
	struct neu_err err;

	views_path(path, "frontline-07/map.neum");
	CHECK_OK(neu_renderer_load_frontline(renderer, path, &err), &err);
	views_path(path, "frontline-volume-01/world.neuv");
	CHECK_OK(neu_renderer_prepare_volume(renderer, path, &err), &err);
	CHECK_OK(neu_renderer_use_volume(renderer, true, &err), &err);
}

/* What fighter 0 of @round sees. NULL for @poses stands everybody still. */
static inline struct neu_team_view
views_team(const struct neu_round *round,
	   const struct neu_fighter_motion *poses, float aim)
{
	static const struct neu_fighter_motion still[NEU_FIGHTERS];

	return (struct neu_team_view){
		.round = round,
		.poses = poses ? poses : still,
		.aim = aim,
	};
}

/*
 * The GPU may be shared: another process's fault can discard a frame as an
 * innocent victim. Redraw it; the frame is deterministic. Draw @frames of the
 * still scene, so the temporal filters settle, and keep the last. The GPU time
 * of the fastest one in milliseconds.
 */
static inline double views_draw(struct neu_renderer *renderer,
				const struct neu_team_view *view, size_t frames)
{
	struct neu_err err = {};
	double fastest;
	double seconds;
	size_t frame;
	int attempt;
	int ret;

	for (attempt = 0; attempt < 5; attempt++) {
		neu_renderer_reset_scene(renderer);
		fastest = 1e9;
		ret = 0;
		for (frame = 0; frame < frames && !ret; frame++) {
			ret = neu_renderer_render_team_queued(
				&seconds, renderer, view, NULL, NULL, &err);
			if (!ret)
				fastest = min(fastest, seconds * 1000.0);
		}
		if (!ret)
			return fastest;
		pr_err("draw failed, attempt %d: %s", attempt, err.msg);
	}
	neu_test_fail(__FILE__, __LINE__, "the frame keeps failing");
}

/*
 * The scenes that compare one shading with another: robots near (close mesh)
 * and far (beyond 6.5 m, the far mesh), the group of five, and the weapon at
 * the hip and in the sight, lit and under a dead bank. The bank at (2.5, -6) is
 * above the near fighter and the hip camera.
 */
struct views_fighter {
	u32 id;
	s32 x;
	s32 z;
	s32 yaw;
};

struct views_scene {
	const char *name;
	struct neu_pose pose;
	s32 pitch;
	float aim;
	bool dark;
	u32 count;
	struct views_fighter fighters[5];
};

static const struct views_scene views_scenes[] = {
	{
		.name = "near",
		.pose = { 2600, -9300, 0 },
		.pitch = -2600,
		.count = 1,
		.fighters = { { 3, 2600, -6500, 180000 } },
	},
	{
		.name = "near-dark",
		.pose = { 2600, -9300, 0 },
		.pitch = -2600,
		.dark = true,
		.count = 1,
		.fighters = { { 3, 2600, -6500, 180000 } },
	},
	{
		.name = "side",
		.pose = { 2600, -9300, 0 },
		.pitch = -2600,
		.count = 1,
		.fighters = { { 3, 2600, -6800, 250000 } },
	},
	{
		.name = "far",
		.pose = { 0, -7950, 0 },
		.pitch = -1500,
		.count = 1,
		.fighters = { { 3, 0, -1000, 180000 } },
	},
	{
		.name = "group",
		.pose = { 0, -7950, 0 },
		.pitch = -5800,
		.count = 5,
		.fighters = {
			{ 1, -2200, -3900, 0 },
			{ 2, -980, -4560, 0 },
			{ 3, 0, -2850, 180000 },
			{ 4, 1150, -4020, 180000 },
			{ 5, 2320, -3750, 180000 },
		},
	},
	{
		.name = "hip",
		.pose = { 2600, -6300, 30000 },
		.pitch = -3000,
	},
	{
		.name = "hip-dark",
		.pose = { 2600, -6300, 30000 },
		.pitch = -3000,
		.dark = true,
	},
	{
		.name = "sight",
		.pose = { 2600, -6300, 30000 },
		.pitch = -3000,
		.aim = 1.0F,
	},
	{
		.name = "hip-wall",
		.pose = { -1500, -19000, 20000 },
		.pitch = -4000,
	},
};

/* A round in which only fighter 0 lives, looking along @pose and @pitch. */
static inline void views_empty_room(struct neu_round *round,
				    struct neu_pose pose, s32 pitch)
{
	size_t i;

	neu_round_init(round);
	round->players[0].pose = pose;
	round->players[0].pitch = pitch;
	for (i = 1; i < NEU_FIGHTERS; i++)
		round->players[i].alive = false;
}

static inline void views_place(struct neu_round *round,
			       const struct views_fighter *fighter)
{
	struct neu_fighter *body = &round->players[fighter->id];

	body->alive = true;
	body->pose = (struct neu_pose){ fighter->x, fighter->z, fighter->yaw };
}

/* @fighters false leaves only the player: the frame without the robots. */
static inline void views_round(struct neu_round *round,
			       const struct views_scene *scene, bool fighters)
{
	u32 i;

	views_empty_room(round, scene->pose, scene->pitch);
	for (i = 0; fighters && i < scene->count; i++)
		views_place(round, &scene->fighters[i]);
	/* Both tubes of the ceiling bank at (2.5, -6). */
	if (scene->dark)
		round->damage.lamps[NEU_WALL_WORDS + 1] |= 3U << 8;
}

#endif /* NEU_TESTS_METAL_VIEWMODEL_VIEWS_H */
